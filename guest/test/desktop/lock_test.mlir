// Lock screen password (desktop/lock.mlir).  test_lock_phc_codec encodes a
// record with salt bytes 0..15 and tag bytes 0x20..0x3f and compares the
// PHC string with the one Python's base64 gives, decodes it back, and
// checks that malformed strings are refused (another algorithm or
// version, a leading zero, m below 8 p, a short or padded salt, a tag one
// character short, a trailing field, an extra parameter).
// test_lock_password (store case: the record lives in the settings)
// removes any password (check: -ENOENT), sets one and checks the right,
// a wrong and an empty password and an overlong one, decodes the stored
// record (the LOCK_KDF_* parameters), then removes it again.
// test_lock_kdf_bench prints the fastest of three checks at the default
// parameters:
//   lock: argon2id m 65536 KiB t 3 p 4 check <us> us
// The greeter (case desktop: the real compositor and hub on virtio-gpu,
// a store for the password, desktop.time= / tz= frozen; lup starts
// compositor, desktop and lock or finds them running, checks the boot
// greeter on the first start and leaves the greeter hidden without a
// password):
// test_lock_screen drives keys through the UI layer (ui_key): lock_now
// locks the desktop, holds the grab (another desk_grab is -EBUSY) and
// arms no minute timer (desktop.time= froze the clock); the idle greeter presents no frame for 500 ms
// and a second lock_now changes nothing; typed text, BackSpace and
// Escape edit the entered code points; without a password Return
// unlocks (lock, grab and timer released, surfaces dropped after the
// fade); with one, Super+L locks, a wrong password clears the field at
// once with "Wrong password" while still locked, typing brings the
// prompt back and the right password unlocks.
// test_lock_input asks tools/desktop_input.py for the same over QMP
// ("DESKTOP KEYS super_l" / "ret", "DESKTOP TYPE word"): Super+L shows
// the greeter, held ("lock: presented ..." then "lock: held") for the
// helper's screendump; a wrong password, held again once shaken and
// cleared; the right one unlocks; without a password Super+L then
// Return locks and unlocks.
// Failure codes name the step.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @kvm_steal_snap(!llvm.ptr)
  llvm.func @kvm_unstolen_ns(!llvm.ptr, i64) -> i64
  llvm.func @lock_phc_encode(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @lock_phc_decode(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @lock_set_password(!llvm.ptr, i64) -> i64
  llvm.func @lock_check_password(!llvm.ptr, i64) -> i64
  llvm.func @settings_password(!llvm.ptr, i64) -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @gpu_available() -> i1
  llvm.func @compositor_start() -> i64
  llvm.func @compositor_stats(!llvm.ptr) -> i64
  llvm.func @compositor_report(!llvm.ptr) -> i64
  llvm.func @desktop_boot() -> i64
  llvm.func @desk_locked() -> i1
  llvm.func @desk_grab(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_ungrab(!llvm.ptr) -> i64
  llvm.func @ui_key(i64, i64, i64) -> i64
  llvm.func @ui_key_lookup(!llvm.ptr, i64) -> i64
  llvm.func @lock_start() -> i64
  llvm.func @lock_now() -> i64
  llvm.func @lock_state(!llvm.ptr) -> i64
  llvm.func @lock_clock_text(i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.mlir.global internal constant @dashes("--:--") {alignment = 1 : i64}

  llvm.mlir.global internal constant @phc_ok("$argon2id$v=19$m=65536,t=3,p=4$AAECAwQFBgcICQoLDA0ODw$ICEiIyQlJicoKSorLC0uLzAxMjM0NTY3ODk6Ozw9Pj8") {alignment = 1 : i64}
  llvm.mlir.global internal constant @phc_alg("$argon2i$v=19$m=65536,t=3,p=4$AAECAwQFBgcICQoLDA0ODw$ICEiIyQlJicoKSorLC0uLzAxMjM0NTY3ODk6Ozw9Pj8") {alignment = 1 : i64}
  llvm.mlir.global internal constant @phc_ver("$argon2id$v=16$m=65536,t=3,p=4$AAECAwQFBgcICQoLDA0ODw$ICEiIyQlJicoKSorLC0uLzAxMjM0NTY3ODk6Ozw9Pj8") {alignment = 1 : i64}
  llvm.mlir.global internal constant @phc_zero("$argon2id$v=19$m=065536,t=3,p=4$AAECAwQFBgcICQoLDA0ODw$ICEiIyQlJicoKSorLC0uLzAxMjM0NTY3ODk6Ozw9Pj8") {alignment = 1 : i64}
  llvm.mlir.global internal constant @phc_small("$argon2id$v=19$m=31,t=3,p=4$AAECAwQFBgcICQoLDA0ODw$ICEiIyQlJicoKSorLC0uLzAxMjM0NTY3ODk6Ozw9Pj8") {alignment = 1 : i64}
  llvm.mlir.global internal constant @phc_salt("$argon2id$v=19$m=65536,t=3,p=4$AAECAwQFBgcICQoLDA0OD$ICEiIyQlJicoKSorLC0uLzAxMjM0NTY3ODk6Ozw9Pj8") {alignment = 1 : i64}
  llvm.mlir.global internal constant @phc_pad("$argon2id$v=19$m=65536,t=3,p=4$AAECAwQFBgcICQoLDA0ODw==$ICEiIyQlJicoKSorLC0uLzAxMjM0NTY3ODk6Ozw9Pj8") {alignment = 1 : i64}
  llvm.mlir.global internal constant @phc_tag("$argon2id$v=19$m=65536,t=3,p=4$AAECAwQFBgcICQoLDA0ODw$ICEiIyQlJicoKSorLC0uLzAxMjM0NTY3ODk6Ozw9Pj") {alignment = 1 : i64}
  llvm.mlir.global internal constant @phc_more("$argon2id$v=19$m=65536,t=3,p=4$AAECAwQFBgcICQoLDA0ODw$ICEiIyQlJicoKSorLC0uLzAxMjM0NTY3ODk6Ozw9Pj8$AA") {alignment = 1 : i64}
  llvm.mlir.global internal constant @phc_param("$argon2id$v=19$m=65536,t=3,p=4,data=AA$AAECAwQFBgcICQoLDA0ODw$ICEiIyQlJicoKSorLC0uLzAxMjM0NTY3ODk6Ozw9Pj8") {alignment = 1 : i64}
  llvm.mlir.global internal constant @pw_right("correct horse battery staple") {alignment = 1 : i64}
  llvm.mlir.global internal constant @pw_wrong("correct horse battery stapler") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_bench("lock: argon2id m 65536 KiB t 3 p 4 check \00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_us(" us\0A\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_nogpu("lock: no gpu, greeter test skipped\0A\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_held("lock: held\0A\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_keys("DESKTOP KEYS \00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_type("DESKTOP TYPE \00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_nl("\0A\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @tag_lock("lock\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @combo_super_l("super_l\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @combo_ret("ret\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @kn_super("Super_L") {alignment = 1 : i64}
  llvm.mlir.global internal constant @kn_l("l") {alignment = 1 : i64}
  llvm.mlir.global internal constant @kn_return("Return") {alignment = 1 : i64}
  llvm.mlir.global internal constant @kn_bs("BackSpace") {alignment = 1 : i64}
  llvm.mlir.global internal constant @kn_esc("Escape") {alignment = 1 : i64}
  // Typed words (each character a key name): the password, a wrong one.
  llvm.mlir.global internal constant @w_ab("ab") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_bad("xyz") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_badz("xyz\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_pw("ring0") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_pwz("ring0\00") {alignment = 1 : i64}
  // A grab client for the refused / free grab checks (never called: no
  // input arrives while it holds the grab).
  llvm.mlir.global internal @lops(dense<0> : tensor<7xi64>) {alignment = 8 : i64} : !llvm.array<7 x i64>

  // The record with salt 0..15 and tag 0x20..0x3f at the defaults.
  func.func private @sample(%rec: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c19 = arith.constant 19 : i64
    %c32 = arith.constant 32 : i64
    %m = arith.constant 65536 : i64
    layout.store %c19, %rec, @lock_phc::@version : i64, !llvm.ptr
    layout.store %m, %rec, @lock_phc::@m : i64, !llvm.ptr
    layout.store %c3, %rec, @lock_phc::@t : i64, !llvm.ptr
    layout.store %c4, %rec, @lock_phc::@p : i64, !llvm.ptr
    %salt = layout.addr %rec, @lock_phc::@salt : !llvm.ptr
    %tag = layout.addr %rec, @lock_phc::@tag : !llvm.ptr
    scf.for %i = %c0 to %c16 step %c1 : i64 {
      %p = llvm.getelementptr %salt[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = arith.trunci %i : i64 to i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    scf.for %i = %c0 to %c32 step %c1 : i64 {
      %p = llvm.getelementptr %tag[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = arith.addi %i, %c32 : i64
      %b = arith.trunci %v : i64 to i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    return
  }

  // Decoding the NUL-less constant s of n bytes fails with -EINVAL.
  func.func private @refused(%acc: i64, %s: !llvm.ptr, %n: i64, %code: i64) -> i64 {
    %einval = arith.constant -22 : i64
    %rsz = layout.size @lock_phc
    %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %e = llvm.call @lock_phc_decode(%s, %n, %rec) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r = func.call @t_expect_eq(%acc, %e, %einval, %code) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // Without a wall clock (desk_time_ns's -ENODATA) the greeter shows the
  // "--:--" placeholder and no date, and reports no minute (no timer).
  func.func @test_lock_clock_text() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %enodata = arith.constant -61 : i64
    %clk = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %date = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %lens = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %into = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c64, %lens : i64, !llvm.ptr
    %m = llvm.call @lock_clock_text(%enodata, %clk, %date, %lens, %into) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %e1 = func.call @t_expect_eq(%c0, %m, %m1, %c1) : (i64, i64, i64, i64) -> i64
    %n1 = llvm.load %lens : !llvm.ptr -> i64
    %e2 = func.call @t_expect_eq(%e1, %n1, %c5, %c2) : (i64, i64, i64, i64) -> i64
    %dash = llvm.mlir.addressof @dashes : !llvm.ptr
    %same = func.call @t_memeq(%clk, %dash, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e3 = func.call @t_expect(%e2, %same, %c3) : (i64, i1, i64) -> i64
    %lp1 = llvm.getelementptr %lens[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n2 = llvm.load %lp1 : !llvm.ptr -> i64
    %e4 = func.call @t_expect_eq(%e3, %n2, %c0, %c4) : (i64, i64, i64, i64) -> i64
    return %e4 : i64
  }

  func.func @test_lock_phc_codec() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c97 = arith.constant 97 : i64
    %c160 = arith.constant 160 : i64
    %emsgsize = arith.constant -90 : i64
    %rsz = layout.size @lock_phc
    %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %back = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c160 x i8 : (i64) -> !llvm.ptr
    func.call @sample(%rec) : (!llvm.ptr) -> ()
    %n = llvm.call @lock_phc_encode(%rec, %buf, %c160) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %n, %c97, %c4) : (i64, i64, i64, i64) -> i64
    %ok = llvm.mlir.addressof @phc_ok : !llvm.ptr
    %same = func.call @t_memeq(%buf, %ok, %c97) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %c5 = arith.constant 5 : i64
    %a1 = func.call @t_expect(%a0, %same, %c5) : (i64, i1, i64) -> i64
    %c96 = arith.constant 96 : i64
    %short = llvm.call @lock_phc_encode(%rec, %buf, %c96) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %c6 = arith.constant 6 : i64
    %a2 = func.call @t_expect_eq(%a1, %short, %emsgsize, %c6) : (i64, i64, i64, i64) -> i64
    %d = llvm.call @lock_phc_decode(%ok, %c97, %back) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %c7 = arith.constant 7 : i64
    %a3 = func.call @t_expect_eq(%a2, %d, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %round = func.call @t_memeq(%rec, %back, %rsz) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %c8 = arith.constant 8 : i64
    %a4 = func.call @t_expect(%a3, %round, %c8) : (i64, i1, i64) -> i64
    // Malformed strings.
    %s1 = llvm.mlir.addressof @phc_alg : !llvm.ptr
    %s2 = llvm.mlir.addressof @phc_ver : !llvm.ptr
    %s3 = llvm.mlir.addressof @phc_zero : !llvm.ptr
    %s4 = llvm.mlir.addressof @phc_small : !llvm.ptr
    %s5 = llvm.mlir.addressof @phc_salt : !llvm.ptr
    %s6 = llvm.mlir.addressof @phc_pad : !llvm.ptr
    %s7 = llvm.mlir.addressof @phc_tag : !llvm.ptr
    %s8 = llvm.mlir.addressof @phc_more : !llvm.ptr
    %s9 = llvm.mlir.addressof @phc_param : !llvm.ptr
    %n1 = arith.constant 96 : i64
    %n2 = arith.constant 97 : i64
    %n3 = arith.constant 98 : i64
    %n4 = arith.constant 94 : i64
    %n5 = arith.constant 96 : i64
    %n6 = arith.constant 99 : i64
    %n7 = arith.constant 96 : i64
    %n8 = arith.constant 100 : i64
    %n9 = arith.constant 105 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %b1 = func.call @refused(%a4, %s1, %n1, %c11) : (i64, !llvm.ptr, i64, i64) -> i64
    %b2 = func.call @refused(%b1, %s2, %n2, %c12) : (i64, !llvm.ptr, i64, i64) -> i64
    %b3 = func.call @refused(%b2, %s3, %n3, %c13) : (i64, !llvm.ptr, i64, i64) -> i64
    %b4 = func.call @refused(%b3, %s4, %n4, %c14) : (i64, !llvm.ptr, i64, i64) -> i64
    %b5 = func.call @refused(%b4, %s5, %n5, %c15) : (i64, !llvm.ptr, i64, i64) -> i64
    %b6 = func.call @refused(%b5, %s6, %n6, %c16) : (i64, !llvm.ptr, i64, i64) -> i64
    %b7 = func.call @refused(%b6, %s7, %n7, %c17) : (i64, !llvm.ptr, i64, i64) -> i64
    %b8 = func.call @refused(%b7, %s8, %n8, %c18) : (i64, !llvm.ptr, i64, i64) -> i64
    %b9 = func.call @refused(%b8, %s9, %n9, %c19) : (i64, !llvm.ptr, i64, i64) -> i64
    // A prefix of the good string (cut inside the tag) is refused too.
    %c20 = arith.constant 20 : i64
    %b10 = func.call @refused(%b9, %ok, %c96, %c20) : (i64, !llvm.ptr, i64, i64) -> i64
    return %b10 : i64
  }

  func.func @test_lock_password() -> i64 attributes {test.cases = "store"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c28 = arith.constant 28 : i64
    %c29 = arith.constant 29 : i64
    %c160 = arith.constant 160 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %right = llvm.mlir.addressof @pw_right : !llvm.ptr
    %wrong = llvm.mlir.addressof @pw_wrong : !llvm.ptr
    %r0 = llvm.call @lock_set_password(%z, %c0) : (!llvm.ptr, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %k0 = llvm.call @lock_check_password(%right, %c28) : (!llvm.ptr, i64) -> i64
    %c2 = arith.constant 2 : i64
    %a1 = func.call @t_expect_eq(%a0, %k0, %enoent, %c2) : (i64, i64, i64, i64) -> i64
    %r1 = llvm.call @lock_set_password(%right, %c28) : (!llvm.ptr, i64) -> i64
    %c3 = arith.constant 3 : i64
    %a2 = func.call @t_expect_eq(%a1, %r1, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %k1 = llvm.call @lock_check_password(%right, %c28) : (!llvm.ptr, i64) -> i64
    %c4 = arith.constant 4 : i64
    %a3 = func.call @t_expect_eq(%a2, %k1, %c1, %c4) : (i64, i64, i64, i64) -> i64
    %k2 = llvm.call @lock_check_password(%wrong, %c29) : (!llvm.ptr, i64) -> i64
    %c5 = arith.constant 5 : i64
    %a4 = func.call @t_expect_eq(%a3, %k2, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %k3 = llvm.call @lock_check_password(%right, %c0) : (!llvm.ptr, i64) -> i64
    %c6 = arith.constant 6 : i64
    %a5 = func.call @t_expect_eq(%a4, %k3, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %big = arith.constant 257 : i64
    %k4 = llvm.call @lock_check_password(%right, %big) : (!llvm.ptr, i64) -> i64
    %c7 = arith.constant 7 : i64
    %a6 = func.call @t_expect_eq(%a5, %k4, %einval, %c7) : (i64, i64, i64, i64) -> i64
    // The stored record: the default parameters, a fresh salt.
    %buf = llvm.alloca %c160 x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @settings_password(%buf, %c160) : (!llvm.ptr, i64) -> i64
    %rsz = layout.size @lock_phc
    %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %d = llvm.call @lock_phc_decode(%buf, %n, %rec) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %c8 = arith.constant 8 : i64
    %a7 = func.call @t_expect_eq(%a6, %d, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %m = layout.load %rec, @lock_phc::@m : !llvm.ptr -> i64
    %t = layout.load %rec, @lock_phc::@t : !llvm.ptr -> i64
    %p = layout.load %rec, @lock_phc::@p : !llvm.ptr -> i64
    %wm = layout.constant @LOCK_KDF_M_KIB
    %wt = layout.constant @LOCK_KDF_T
    %wp = layout.constant @LOCK_KDF_P
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %a8 = func.call @t_expect_eq(%a7, %m, %wm, %c9) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %t, %wt, %c10) : (i64, i64, i64, i64) -> i64
    %a10 = func.call @t_expect_eq(%a9, %p, %wp, %c11) : (i64, i64, i64, i64) -> i64
    // Setting the same password again draws a new salt: another record.
    %r2 = llvm.call @lock_set_password(%right, %c28) : (!llvm.ptr, i64) -> i64
    %buf2 = llvm.alloca %c160 x i8 : (i64) -> !llvm.ptr
    %n2 = llvm.call @settings_password(%buf2, %c160) : (!llvm.ptr, i64) -> i64
    %samelen = arith.cmpi eq, %n, %n2 : i64
    %same = func.call @t_memeq(%buf, %buf2, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %both = arith.andi %samelen, %same : i1
    %true = arith.constant true
    %differ = arith.xori %both, %true : i1
    %c12 = arith.constant 12 : i64
    %a11 = func.call @t_expect(%a10, %differ, %c12) : (i64, i1, i64) -> i64
    %k5 = llvm.call @lock_check_password(%right, %c28) : (!llvm.ptr, i64) -> i64
    %c13 = arith.constant 13 : i64
    %a12 = func.call @t_expect_eq(%a11, %k5, %c1, %c13) : (i64, i64, i64, i64) -> i64
    %r3 = llvm.call @lock_set_password(%z, %c0) : (!llvm.ptr, i64) -> i64
    %k6 = llvm.call @lock_check_password(%right, %c28) : (!llvm.ptr, i64) -> i64
    %c14 = arith.constant 14 : i64
    %a13 = func.call @t_expect_eq(%a12, %k6, %enoent, %c14) : (i64, i64, i64, i64) -> i64
    return %a13 : i64
  }

  func.func @test_lock_kdf_bench() -> i64 attributes {test.cases = "store"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c28 = arith.constant 28 : i64
    %c1000 = arith.constant 1000 : i64
    %big = arith.constant 9223372036854775807 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %right = llvm.mlir.addressof @pw_right : !llvm.ptr
    %r0 = llvm.call @lock_set_password(%right, %c28) : (!llvm.ptr, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %r:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%best = %big, %e = %a0) -> (i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %k = llvm.call @lock_check_password(%right, %c28) : (!llvm.ptr, i64) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %t1, %t0 : i64
      %b1 = arith.minsi %best, %dt : i64
      %c2 = arith.constant 2 : i64
      %e1 = func.call @t_expect_eq(%e, %k, %c1, %c2) : (i64, i64, i64, i64) -> i64
      scf.yield %b1, %e1 : i64, i64
    }
    %m = llvm.mlir.addressof @m_bench : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %us = arith.divui %r#0, %c1000 : i64
    llvm.call @putu64(%us) : (i64) -> ()
    %mu = llvm.mlir.addressof @m_us : !llvm.ptr
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    %r1 = llvm.call @lock_set_password(%z, %c0) : (!llvm.ptr, i64) -> i64
    %c4 = arith.constant 4 : i64
    %a1 = func.call @t_expect_eq(%r#1, %r1, %c0, %c4) : (i64, i64, i64, i64) -> i64
    return %a1 : i64
  }

  //===-- the greeter (case desktop) ----------------------------------------===//

  // lock_state word i (-1 when the lock is not started).
  func.func private @lst(%i: i64) -> i64 {
    %cm1 = arith.constant -1 : i64
    %c0 = arith.constant 0 : i64
    %n = layout.constant @LOCK_ST_WORDS
    %out = llvm.alloca %n x i64 : (i64) -> !llvm.ptr
    %e = llvm.call @lock_state(%out) : (!llvm.ptr) -> i64
    %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    %r = arith.select %ok, %v, %cm1 : i64
    return %r : i64
  }

  // Polls every 5 ms, at most span_ms of guest time (wall time less the
  // most steal time any vCPU accrued meanwhile: kvm_unstolen_ns,
  // core/clock.mlir), until lock_state word i is v.
  func.func private @wait_lst(%i: i64, %v: i64, %span_ms: i64) -> i1 {
    %false = arith.constant false
    %true = arith.constant true
    %step = arith.constant 5000000 : i64
    %ms = arith.constant 1000000 : i64
    %span = arith.muli %span_ms, %ms : i64
    %ncpu = layout.constant @MAX_CPUS
    %snap = llvm.alloca %ncpu x i64 : (i64) -> !llvm.ptr
    llvm.call @kvm_steal_snap(%snap) : (!llvm.ptr) -> ()
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %done = scf.while (%ok = %false) : (i1) -> i1 {
      %now = llvm.call @monotonic_ns() : () -> i64
      %wall = arith.subi %now, %t0 : i64
      %ran = llvm.call @kvm_unstolen_ns(%snap, %wall) : (!llvm.ptr, i64) -> i64
      %early = arith.cmpi slt, %ran, %span : i64
      %no = arith.xori %ok, %true : i1
      %more = arith.andi %early, %no : i1
      scf.condition(%more) %ok : i1
    } do {
    ^bb0(%ok: i1):
      %got0 = func.call @lst(%i) : (i64) -> i64
      %got = arith.cmpi eq, %got0, %v : i64
      %no = arith.xori %got, %true : i1
      scf.if %no {
        %sl = llvm.call @sleep_ns(%step) : (i64) -> i1
      }
      scf.yield %got : i1
    }
    %last0 = func.call @lst(%i) : (i64) -> i64
    %last = arith.cmpi eq, %last0, %v : i64
    %r = arith.ori %done, %last : i1
    return %r : i1
  }

  // Key events through the UI layer, as a device sends them (io/ui.mlir).
  func.func private @lkey(%name: !llvm.ptr, %len: i64, %v: i64) {
    %c0 = arith.constant 0 : i64
    %code = llvm.call @ui_key_lookup(%name, %len) : (!llvm.ptr, i64) -> i64
    %r = llvm.call @ui_key(%c0, %code, %v) : (i64, i64, i64) -> i64
    return
  }
  func.func private @ltap(%name: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    func.call @lkey(%name, %len, %c1) : (!llvm.ptr, i64, i64) -> ()
    func.call @lkey(%name, %len, %c0) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  // Taps the keys of the n characters at s (each a key name of 1 byte).
  func.func private @ltype(%s: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @ltap(%p, %c1) : (!llvm.ptr, i64) -> ()
    }
    return
  }
  func.func private @lsuper_l() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %sup = llvm.mlir.addressof @kn_super : !llvm.ptr
    %l = llvm.mlir.addressof @kn_l : !llvm.ptr
    func.call @lkey(%sup, %c7, %c1) : (!llvm.ptr, i64, i64) -> ()
    func.call @ltap(%l, %c1) : (!llvm.ptr, i64) -> ()
    func.call @lkey(%sup, %c7, %c0) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  func.func private @lreturn() {
    %c6 = arith.constant 6 : i64
    %k = llvm.mlir.addressof @kn_return : !llvm.ptr
    func.call @ltap(%k, %c6) : (!llvm.ptr, i64) -> ()
    return
  }

  // Starts the compositor, the desktop and the lock (or finds them
  // running) and leaves the greeter hidden, its surfaces released, with
  // no password: 0, 1 no GPU (skip), else a failure code (90..).  The
  // first start shows the boot greeter: locked, grabbed, clock armed.
  func.func private @lup() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %span = arith.constant 10000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %avail = llvm.call @gpu_available() : () -> i1
    cf.cond_br %avail, ^start, ^out(%c1 : i64)
  ^start:
    %r = llvm.call @compositor_start() : () -> i64
    %d = llvm.call @desktop_boot() : () -> i64
    %ok0 = arith.cmpi eq, %r, %c0 : i64
    %ok1 = arith.cmpi eq, %r, %ebusy : i64
    %rok = arith.ori %ok0, %ok1 : i1
    %dok0 = arith.cmpi eq, %d, %c0 : i64
    %dok1 = arith.cmpi eq, %d, %ebusy : i64
    %dok = arith.ori %dok0, %dok1 : i1
    %up = arith.andi %rok, %dok : i1
    %c90 = arith.constant 90 : i64
    cf.cond_br %up, ^pw, ^out(%c90 : i64)
  ^pw:
    %p = llvm.call @lock_set_password(%z, %c0) : (!llvm.ptr, i64) -> i64
    %c91 = arith.constant 91 : i64
    %a0 = func.call @t_expect_eq(%c0, %p, %c0, %c91) : (i64, i64, i64, i64) -> i64
    %l = llvm.call @lock_start() : () -> i64
    %first = arith.cmpi eq, %l, %c0 : i64
    %lbusy = arith.cmpi eq, %l, %ebusy : i64
    %lok = arith.ori %first, %lbusy : i1
    %c92 = arith.constant 92 : i64
    %a1 = func.call @t_expect(%a0, %lok, %c92) : (i64, i1, i64) -> i64
    %ishown = layout.constant @LOCK_ST_SHOWN
    %iclock = layout.constant @LOCK_ST_CLOCK
    %ilay = layout.constant @LOCK_ST_LAYERS
    %a2 = scf.if %first -> (i64) {
      %s = func.call @wait_lst(%ishown, %c1, %span) : (i64, i64, i64) -> i1
      %c93 = arith.constant 93 : i64
      %b0 = func.call @t_expect(%a1, %s, %c93) : (i64, i1, i64) -> i64
      %lk = llvm.call @desk_locked() : () -> i1
      %c94 = arith.constant 94 : i64
      %b1 = func.call @t_expect(%b0, %lk, %c94) : (i64, i1, i64) -> i64
      // desktop.time= froze the clock: no minute timer.
      %ckv = func.call @lst(%iclock) : (i64) -> i64
      %ck = arith.cmpi eq, %ckv, %c0 : i64
      %c95 = arith.constant 95 : i64
      %b2 = func.call @t_expect(%b1, %ck, %c95) : (i64, i1, i64) -> i64
      scf.yield %b2 : i64
    } else {
      scf.yield %a1 : i64
    }
    // Unlock (no password: Return) when shown; then the fade lands.
    %shown = func.call @lst(%ishown) : (i64) -> i64
    %isup = arith.cmpi eq, %shown, %c1 : i64
    scf.if %isup {
      func.call @lreturn() : () -> ()
    }
    %h = func.call @wait_lst(%ishown, %c0, %span) : (i64, i64, i64) -> i1
    %g = func.call @wait_lst(%ilay, %c0, %span) : (i64, i64, i64) -> i1
    %hg = arith.andi %h, %g : i1
    %c96 = arith.constant 96 : i64
    %a3 = func.call @t_expect(%a2, %hg, %c96) : (i64, i1, i64) -> i64
    cf.br ^out(%a3 : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // Presents of the compositor so far.
  func.func private @presents() -> i64 {
    %c6 = arith.constant 6 : i64
    %out = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %e = llvm.call @compositor_stats(%out) : (!llvm.ptr) -> i64
    %v = llvm.load %out : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @test_lock_screen() -> i64 attributes {test.cases = "desktop", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %ebusy = arith.constant -16 : i64
    %span = arith.constant 10000 : i64
    %quiet = arith.constant 500000000 : i64
    %settle = arith.constant 300000000 : i64
    %true = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %ishown = layout.constant @LOCK_ST_SHOWN
    %ihint = layout.constant @LOCK_ST_HINT
    %ient = layout.constant @LOCK_ST_ENTERED
    %iclock = layout.constant @LOCK_ST_CLOCK
    %ilay = layout.constant @LOCK_ST_LAYERS
    %henter = layout.constant @LOCK_H_ENTER
    %hwrong = layout.constant @LOCK_H_WRONG
    %u = func.call @lup() : () -> i64
    %skip = arith.cmpi eq, %u, %c1 : i64
    cf.cond_br %skip, ^skip, ^run
  ^skip:
    %m = llvm.mlir.addressof @m_nogpu : !llvm.ptr
    %sk = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
    cf.br ^out(%sk : i64)
  ^run:
    // Hidden: no minute timer, no lock, no grab.
    %ck0 = func.call @lst(%iclock) : (i64) -> i64
    %e0 = func.call @t_expect_eq(%u, %ck0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %lk0 = llvm.call @desk_locked() : () -> i1
    %nlk0 = arith.xori %lk0, %true : i1
    %e1 = func.call @t_expect(%e0, %nlk0, %c2) : (i64, i1, i64) -> i64
    // lock_now shows the greeter: locked, the grab held (another grab is
    // refused), no minute timer (the clock is frozen: nothing to wait
    // for), the hint "Press Return".
    %n0 = llvm.call @lock_now() : () -> i64
    %e2 = func.call @t_expect_eq(%e1, %n0, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %s1 = func.call @wait_lst(%ishown, %c1, %span) : (i64, i64, i64) -> i1
    %c7 = arith.constant 7 : i64
    %e3 = func.call @t_expect(%e2, %s1, %c7) : (i64, i1, i64) -> i64
    %lk1 = llvm.call @desk_locked() : () -> i1
    %c8 = arith.constant 8 : i64
    %e4 = func.call @t_expect(%e3, %lk1, %c8) : (i64, i1, i64) -> i64
    %ops = llvm.mlir.addressof @lops : !llvm.ptr
    %g1 = llvm.call @desk_grab(%ops, %ops) : (!llvm.ptr, !llvm.ptr) -> i64
    %e5 = func.call @t_expect_eq(%e4, %g1, %ebusy, %c9) : (i64, i64, i64, i64) -> i64
    %ck1 = func.call @lst(%iclock) : (i64) -> i64
    %c10 = arith.constant 10 : i64
    %e6 = func.call @t_expect_eq(%e5, %ck1, %c0, %c10) : (i64, i64, i64, i64) -> i64
    %h1 = func.call @lst(%ihint) : (i64) -> i64
    %c11 = arith.constant 11 : i64
    %e7 = func.call @t_expect_eq(%e6, %h1, %henter, %c11) : (i64, i64, i64, i64) -> i64
    // Still water: the shown, idle greeter presents nothing, and
    // lock_now while shown changes nothing.
    %sl0 = llvm.call @sleep_ns(%settle) : (i64) -> i1
    %p0 = func.call @presents() : () -> i64
    %n1 = llvm.call @lock_now() : () -> i64
    %sl1 = llvm.call @sleep_ns(%quiet) : (i64) -> i1
    %p1 = func.call @presents() : () -> i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %e8 = func.call @t_expect_eq(%e7, %n1, %c0, %c12) : (i64, i64, i64, i64) -> i64
    %e9 = func.call @t_expect_eq(%e8, %p1, %p0, %c13) : (i64, i64, i64, i64) -> i64
    // Editing: two code points, BackSpace one, Escape none.
    %ab = llvm.mlir.addressof @w_ab : !llvm.ptr
    func.call @ltype(%ab, %c2) : (!llvm.ptr, i64) -> ()
    %t2 = func.call @wait_lst(%ient, %c2, %span) : (i64, i64, i64) -> i1
    %c14 = arith.constant 14 : i64
    %e10 = func.call @t_expect(%e9, %t2, %c14) : (i64, i1, i64) -> i64
    %kbs = llvm.mlir.addressof @kn_bs : !llvm.ptr
    func.call @ltap(%kbs, %c9) : (!llvm.ptr, i64) -> ()
    %t1 = func.call @wait_lst(%ient, %c1, %span) : (i64, i64, i64) -> i1
    %c15 = arith.constant 15 : i64
    %e11 = func.call @t_expect(%e10, %t1, %c15) : (i64, i1, i64) -> i64
    %kesc = llvm.mlir.addressof @kn_esc : !llvm.ptr
    func.call @ltap(%kesc, %c6) : (!llvm.ptr, i64) -> ()
    %t0 = func.call @wait_lst(%ient, %c0, %span) : (i64, i64, i64) -> i1
    %c16 = arith.constant 16 : i64
    %e12 = func.call @t_expect(%e11, %t0, %c16) : (i64, i1, i64) -> i64
    // No password: Return unlocks; lock, grab and timer released, the
    // surfaces dropped once the fade landed.
    func.call @lreturn() : () -> ()
    %s0 = func.call @wait_lst(%ishown, %c0, %span) : (i64, i64, i64) -> i1
    %c17 = arith.constant 17 : i64
    %e13 = func.call @t_expect(%e12, %s0, %c17) : (i64, i1, i64) -> i64
    %lk2 = llvm.call @desk_locked() : () -> i1
    %nlk2 = arith.xori %lk2, %true : i1
    %c18 = arith.constant 18 : i64
    %e14 = func.call @t_expect(%e13, %nlk2, %c18) : (i64, i1, i64) -> i64
    %ck2 = func.call @lst(%iclock) : (i64) -> i64
    %c19 = arith.constant 19 : i64
    %e15 = func.call @t_expect_eq(%e14, %ck2, %c0, %c19) : (i64, i64, i64, i64) -> i64
    %g2 = llvm.call @desk_grab(%ops, %ops) : (!llvm.ptr, !llvm.ptr) -> i64
    %ug2 = llvm.call @desk_ungrab(%ops) : (!llvm.ptr) -> i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %e16 = func.call @t_expect_eq(%e15, %g2, %c0, %c20) : (i64, i64, i64, i64) -> i64
    %e17 = func.call @t_expect_eq(%e16, %ug2, %c0, %c21) : (i64, i64, i64, i64) -> i64
    %gone = func.call @wait_lst(%ilay, %c0, %span) : (i64, i64, i64) -> i1
    %c22 = arith.constant 22 : i64
    %e18 = func.call @t_expect(%e17, %gone, %c22) : (i64, i1, i64) -> i64
    // A password, Super+L: a wrong one clears the field at once and shows
    // "Wrong password" (still locked); typing brings the prompt back; the
    // right one unlocks.
    %pw = llvm.mlir.addressof @w_pw : !llvm.ptr
    %sp = llvm.call @lock_set_password(%pw, %c5) : (!llvm.ptr, i64) -> i64
    %c23 = arith.constant 23 : i64
    %e19 = func.call @t_expect_eq(%e18, %sp, %c0, %c23) : (i64, i64, i64, i64) -> i64
    func.call @lsuper_l() : () -> ()
    %s2 = func.call @wait_lst(%ishown, %c1, %span) : (i64, i64, i64) -> i1
    %c24 = arith.constant 24 : i64
    %e20 = func.call @t_expect(%e19, %s2, %c24) : (i64, i1, i64) -> i64
    %bad = llvm.mlir.addressof @w_bad : !llvm.ptr
    %c3 = arith.constant 3 : i64
    func.call @ltype(%bad, %c3) : (!llvm.ptr, i64) -> ()
    %t3 = func.call @wait_lst(%ient, %c3, %span) : (i64, i64, i64) -> i1
    %c25 = arith.constant 25 : i64
    %e21 = func.call @t_expect(%e20, %t3, %c25) : (i64, i1, i64) -> i64
    func.call @lreturn() : () -> ()
    %w = func.call @wait_lst(%ihint, %hwrong, %span) : (i64, i64, i64) -> i1
    %c26 = arith.constant 26 : i64
    %e22 = func.call @t_expect(%e21, %w, %c26) : (i64, i1, i64) -> i64
    %ent = func.call @lst(%ient) : (i64) -> i64
    %c27 = arith.constant 27 : i64
    %e23 = func.call @t_expect_eq(%e22, %ent, %c0, %c27) : (i64, i64, i64, i64) -> i64
    %sh = func.call @lst(%ishown) : (i64) -> i64
    %lk3 = llvm.call @desk_locked() : () -> i1
    %c28 = arith.constant 28 : i64
    %c29 = arith.constant 29 : i64
    %e24 = func.call @t_expect_eq(%e23, %sh, %c1, %c28) : (i64, i64, i64, i64) -> i64
    %e25 = func.call @t_expect(%e24, %lk3, %c29) : (i64, i1, i64) -> i64
    %r1 = llvm.mlir.addressof @w_pw : !llvm.ptr
    func.call @ltype(%r1, %c1) : (!llvm.ptr, i64) -> ()
    %hb = func.call @wait_lst(%ihint, %henter, %span) : (i64, i64, i64) -> i1
    %c30 = arith.constant 30 : i64
    %e26 = func.call @t_expect(%e25, %hb, %c30) : (i64, i1, i64) -> i64
    %rest = llvm.getelementptr %r1[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %c4 = arith.constant 4 : i64
    func.call @ltype(%rest, %c4) : (!llvm.ptr, i64) -> ()
    %t5 = func.call @wait_lst(%ient, %c5, %span) : (i64, i64, i64) -> i1
    %c31 = arith.constant 31 : i64
    %e27 = func.call @t_expect(%e26, %t5, %c31) : (i64, i1, i64) -> i64
    func.call @lreturn() : () -> ()
    %s3 = func.call @wait_lst(%ishown, %c0, %span) : (i64, i64, i64) -> i1
    %lk4 = llvm.call @desk_locked() : () -> i1
    %nlk4 = arith.xori %lk4, %true : i1
    %c32 = arith.constant 32 : i64
    %c33 = arith.constant 33 : i64
    %e28 = func.call @t_expect(%e27, %s3, %c32) : (i64, i1, i64) -> i64
    %e29 = func.call @t_expect(%e28, %nlk4, %c33) : (i64, i1, i64) -> i64
    %gone2 = func.call @wait_lst(%ilay, %c0, %span) : (i64, i64, i64) -> i1
    %c34 = arith.constant 34 : i64
    %e30 = func.call @t_expect(%e29, %gone2, %c34) : (i64, i1, i64) -> i64
    %rp = llvm.call @lock_set_password(%z, %c0) : (!llvm.ptr, i64) -> i64
    %c35 = arith.constant 35 : i64
    %e31 = func.call @t_expect_eq(%e30, %rp, %c0, %c35) : (i64, i64, i64, i64) -> i64
    cf.br ^out(%e31 : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // Asks the host helper (tools/desktop_input.py) for a key chord / word.
  func.func private @ask(%what: !llvm.ptr, %arg: !llvm.ptr) {
    llvm.call @puts(%what) : (!llvm.ptr) -> ()
    llvm.call @puts(%arg) : (!llvm.ptr) -> ()
    %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    return
  }

  // Waits until the greeter settled (LOCK_ST_SETTLED: built, placed, its
  // last edit committed; "shown" alone is set before the build), reports
  // it ("lock: presented ...") and holds it 3 s for the helper's
  // screendump ("lock: held").
  func.func private @hold(%acc: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %span = arith.constant 30000 : i64
    %settle = arith.constant 300000000 : i64
    %hold = arith.constant 3000000000 : i64
    %iset = layout.constant @LOCK_ST_SETTLED
    %ok = func.call @wait_lst(%iset, %c1, %span) : (i64, i64, i64) -> i1
    %a0 = func.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
    %tag = llvm.mlir.addressof @tag_lock : !llvm.ptr
    %r = llvm.call @compositor_report(%tag) : (!llvm.ptr) -> i64
    %a = func.call @t_expect_eq(%a0, %r, %c0, %code) : (i64, i64, i64, i64) -> i64
    %s0 = llvm.call @sleep_ns(%settle) : (i64) -> i1
    %m = llvm.mlir.addressof @m_held : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %s1 = llvm.call @sleep_ns(%hold) : (i64) -> i1
    return %a : i64
  }

  func.func @test_lock_input() -> i64 attributes {test.cases = "desktop", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %span = arith.constant 30000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ishown = layout.constant @LOCK_ST_SHOWN
    %ihint = layout.constant @LOCK_ST_HINT
    %ient = layout.constant @LOCK_ST_ENTERED
    %ilay = layout.constant @LOCK_ST_LAYERS
    %hwrong = layout.constant @LOCK_H_WRONG
    %keys = llvm.mlir.addressof @m_keys : !llvm.ptr
    %type = llvm.mlir.addressof @m_type : !llvm.ptr
    %superl = llvm.mlir.addressof @combo_super_l : !llvm.ptr
    %ret = llvm.mlir.addressof @combo_ret : !llvm.ptr
    %u = func.call @lup() : () -> i64
    %skip = arith.cmpi eq, %u, %c1 : i64
    cf.cond_br %skip, ^skip, ^run
  ^skip:
    %m = llvm.mlir.addressof @m_nogpu : !llvm.ptr
    %sk = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
    cf.br ^out(%sk : i64)
  ^run:
    // A password; Super+L over QMP shows the greeter: held for a dump.
    %pw = llvm.mlir.addressof @w_pw : !llvm.ptr
    %sp = llvm.call @lock_set_password(%pw, %c5) : (!llvm.ptr, i64) -> i64
    %c2 = arith.constant 2 : i64
    %e0 = func.call @t_expect_eq(%u, %sp, %c0, %c2) : (i64, i64, i64, i64) -> i64
    func.call @ask(%keys, %superl) : (!llvm.ptr, !llvm.ptr) -> ()
    %s1 = func.call @wait_lst(%ishown, %c1, %span) : (i64, i64, i64) -> i1
    %c3 = arith.constant 3 : i64
    %e1 = func.call @t_expect(%e0, %s1, %c3) : (i64, i1, i64) -> i64
    %c4 = arith.constant 4 : i64
    %e2 = func.call @hold(%e1, %c4) : (i64, i64) -> i64
    // A wrong password typed over QMP: shaken, cleared, "Wrong password";
    // the settled greeter held for a dump.
    %bad = llvm.mlir.addressof @w_badz : !llvm.ptr
    func.call @ask(%type, %bad) : (!llvm.ptr, !llvm.ptr) -> ()
    %c3n = arith.constant 3 : i64
    %t3 = func.call @wait_lst(%ient, %c3n, %span) : (i64, i64, i64) -> i1
    %c6 = arith.constant 6 : i64
    %e3 = func.call @t_expect(%e2, %t3, %c6) : (i64, i1, i64) -> i64
    func.call @ask(%keys, %ret) : (!llvm.ptr, !llvm.ptr) -> ()
    %w = func.call @wait_lst(%ihint, %hwrong, %span) : (i64, i64, i64) -> i1
    %c7 = arith.constant 7 : i64
    %e4 = func.call @t_expect(%e3, %w, %c7) : (i64, i1, i64) -> i64
    %ent = func.call @lst(%ient) : (i64) -> i64
    %c8 = arith.constant 8 : i64
    %e5 = func.call @t_expect_eq(%e4, %ent, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %c9 = arith.constant 9 : i64
    %e6 = func.call @hold(%e5, %c9) : (i64, i64) -> i64
    // The right password unlocks.
    %pwz = llvm.mlir.addressof @w_pwz : !llvm.ptr
    func.call @ask(%type, %pwz) : (!llvm.ptr, !llvm.ptr) -> ()
    %t5 = func.call @wait_lst(%ient, %c5, %span) : (i64, i64, i64) -> i1
    %c10 = arith.constant 10 : i64
    %e7 = func.call @t_expect(%e6, %t5, %c10) : (i64, i1, i64) -> i64
    func.call @ask(%keys, %ret) : (!llvm.ptr, !llvm.ptr) -> ()
    %s0 = func.call @wait_lst(%ishown, %c0, %span) : (i64, i64, i64) -> i1
    %c11 = arith.constant 11 : i64
    %e8 = func.call @t_expect(%e7, %s0, %c11) : (i64, i1, i64) -> i64
    %g0 = func.call @wait_lst(%ilay, %c0, %span) : (i64, i64, i64) -> i1
    %c12 = arith.constant 12 : i64
    %e9 = func.call @t_expect(%e8, %g0, %c12) : (i64, i1, i64) -> i64
    // No password: Super+L, then Return alone unlocks.
    %rp = llvm.call @lock_set_password(%z, %c0) : (!llvm.ptr, i64) -> i64
    %c13 = arith.constant 13 : i64
    %e10 = func.call @t_expect_eq(%e9, %rp, %c0, %c13) : (i64, i64, i64, i64) -> i64
    func.call @ask(%keys, %superl) : (!llvm.ptr, !llvm.ptr) -> ()
    %s2 = func.call @wait_lst(%ishown, %c1, %span) : (i64, i64, i64) -> i1
    %c14 = arith.constant 14 : i64
    %e11 = func.call @t_expect(%e10, %s2, %c14) : (i64, i1, i64) -> i64
    func.call @ask(%keys, %ret) : (!llvm.ptr, !llvm.ptr) -> ()
    %s3 = func.call @wait_lst(%ishown, %c0, %span) : (i64, i64, i64) -> i1
    %c15 = arith.constant 15 : i64
    %e12 = func.call @t_expect(%e11, %s3, %c15) : (i64, i1, i64) -> i64
    %g1 = func.call @wait_lst(%ilay, %c0, %span) : (i64, i64, i64) -> i1
    %c16 = arith.constant 16 : i64
    %e13 = func.call @t_expect(%e12, %g1, %c16) : (i64, i1, i64) -> i64
    cf.br ^out(%e13 : i64)
  ^out(%res: i64):
    return %res : i64
  }
}
