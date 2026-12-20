// Desktop settings shell commands (guest/apps/commands.txt): theme,
// wallpaper, tz, motion, passwd.  Each is `fn(stage context) -> status`
// over the shell's output API (apps/shell.mlir); values are kept by
// desktop/settings.mlir (durable in the default store), the wallpaper by
// desktop/wallpaper.mlir, the password by desktop/lock.mlir.
//
//   theme [dark|light]           prints "theme: dark|light" (after setting
//                                it: the scheme switches at once)
//   wallpaper [<id>|default]     prints "wallpaper: default" or
//                                "wallpaper: 0x<id>" (after showing object
//                                <id> or the default)
//   tz [<POSIX TZ>|utc]          prints "tz: <string>" (stored), "tz:
//                                <string> (boot)" (the boot argument tz=)
//                                or "tz: UTC (default)"; utc stores "UTC0",
//                                which overrides the boot argument
//   motion [reduce|full]         prints "motion: reduce|full"
//   passwd                       asks "new password: " and "retype
//                                password: " on the session without echo
//                                (sh_read_secret); equal entries are hashed
//                                and stored ("passwd: password set"),
//                                different ones print "passwd: passwords
//                                differ" and an empty one "passwd: empty
//                                password" (status 1: an empty entry never
//                                removes the password).  The entries are
//                                wiped.
//   passwd -d                    removes the password ("passwd: password
//                                removed"), the one explicit way to
//                                remove it.
// Bad arguments print the usage line (status 2); a failed change prints
// "<command>: <errno name>" (status 1) and changes nothing.  O(1) each
// apart from the work of the change (a store commit; an image decode and
// scaling; an Argon2id hash).
module {
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_puthex(!llvm.ptr, i64) -> i64
  llvm.func @sh_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_parse_u64(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sh_read_secret(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @boot_arg(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @ct_memeq(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @ct_wipe(!llvm.ptr, i64)
  llvm.func @settings_get(i64) -> i64
  llvm.func @settings_set(i64, i64) -> i64
  llvm.func @settings_tz_string(!llvm.ptr, i64) -> i64
  llvm.func @settings_set_tz(!llvm.ptr, i64) -> i64
  llvm.func @wallpaper_set_object(i64) -> i64
  llvm.func @wallpaper_reset() -> i64
  llvm.func @lock_set_password(!llvm.ptr, i64) -> i64

  llvm.mlir.global external constant @sh_usage_theme() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_wallpaper() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_tz() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_motion() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_passwd() : !llvm.array<0 x i8>

  llvm.mlir.global internal constant @n_theme("theme\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @n_wallpaper("wallpaper\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @n_tz("tz\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @n_motion("motion\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @n_passwd("passwd\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_dark("dark\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_light("light\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_default("default\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_utc("utc\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_reduce("reduce\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_full("full\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @s_utc0("UTC0") {alignment = 1 : i64}
  llvm.mlir.global internal constant @k_tz("tz") {alignment = 1 : i64}
  llvm.mlir.global internal constant @o_theme("theme: \00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @o_wall("wallpaper: \00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @o_0x("0x\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @o_tz("tz: \00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @o_boot(" (boot)\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @o_utc("UTC (default)\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @o_motion("motion: \00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @o_nl("\0A\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @p_new("new password: \00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @p_again("retype password: \00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @o_set("passwd: password set\0A\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @o_removed("passwd: password removed\0A\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @o_empty("passwd: empty password\0A\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @w_remove("-d\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @o_differ("passwd: passwords differ\0A\00") {alignment = 1 : i64}

  // "<prefix><word>\n".
  func.func private @line(%ctx: !llvm.ptr, %prefix: !llvm.ptr, %word: !llvm.ptr) -> i64 {
    %a = llvm.call @sh_puts(%ctx, %prefix) : (!llvm.ptr, !llvm.ptr) -> i64
    %b = llvm.call @sh_puts(%ctx, %word) : (!llvm.ptr, !llvm.ptr) -> i64
    %nl = llvm.mlir.addressof @o_nl : !llvm.ptr
    %c = llvm.call @sh_puts(%ctx, %nl) : (!llvm.ptr, !llvm.ptr) -> i64
    %c0 = arith.constant 0 : i64
    return %c0 : i64
  }

  // Which of two words argument 1 is: 0 the first, 1 the second, -1
  // neither.
  func.func private @choice(%ctx: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %ia = llvm.call @sh_arg_is(%ctx, %c1, %a) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %ib = llvm.call @sh_arg_is(%ctx, %c1, %b) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %x = arith.select %ib, %c1, %cm1 : i64
    %r = arith.select %ia, %c0, %x : i64
    return %r : i64
  }

  // A two-word integer setting: `name` prints it, `name <w0|w1>` sets it
  // to v0 or v1 first.  Values other than v0 print as w1.
  func.func private @two_way(%ctx: !llvm.ptr, %key: i64, %name: !llvm.ptr, %prefix: !llvm.ptr, %usage: !llvm.ptr, %w0: !llvm.ptr, %v0: i64, %w1: !llvm.ptr, %v1: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %show = arith.cmpi eq, %argc, %c1 : i64
    %one = arith.cmpi eq, %argc, %c2 : i64
    cf.cond_br %show, ^print, ^arg
  ^arg:
    cf.cond_br %one, ^which, ^usage
  ^which:
    %ch = func.call @choice(%ctx, %w0, %w1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %bad = arith.cmpi slt, %ch, %c0 : i64
    cf.cond_br %bad, ^usage, ^set
  ^set:
    %is0 = arith.cmpi eq, %ch, %c0 : i64
    %v = arith.select %is0, %v0, %v1 : i64
    %e = llvm.call @settings_set(%key, %v) : (i64, i64) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    cf.cond_br %ok, ^print, ^fail(%e : i64)
  ^fail(%err: i64):
    %f = llvm.call @sh_fail(%ctx, %name, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %f : i64
  ^usage:
    %u = llvm.call @sh_usage(%ctx, %usage) : (!llvm.ptr, !llvm.ptr) -> i64
    return %u : i64
  ^print:
    %cur = llvm.call @settings_get(%key) : (i64) -> i64
    %first = arith.cmpi eq, %cur, %v0 : i64
    %w = arith.select %first, %w0, %w1 : !llvm.ptr
    %r = func.call @line(%ctx, %prefix, %w) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @sh_cmd_theme(%ctx: !llvm.ptr) -> i64 {
    %k = layout.constant @SET_SCHEME
    %n = llvm.mlir.addressof @n_theme : !llvm.ptr
    %p = llvm.mlir.addressof @o_theme : !llvm.ptr
    %u = llvm.mlir.addressof @sh_usage_theme : !llvm.ptr
    %wd = llvm.mlir.addressof @w_dark : !llvm.ptr
    %wl = llvm.mlir.addressof @w_light : !llvm.ptr
    %vd = layout.constant @SCHEME_DARK
    %vl = layout.constant @SCHEME_LIGHT
    %r = func.call @two_way(%ctx, %k, %n, %p, %u, %wd, %vd, %wl, %vl) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @sh_cmd_motion(%ctx: !llvm.ptr) -> i64 {
    %k = layout.constant @SET_MOTION
    %n = llvm.mlir.addressof @n_motion : !llvm.ptr
    %p = llvm.mlir.addressof @o_motion : !llvm.ptr
    %u = llvm.mlir.addressof @sh_usage_motion : !llvm.ptr
    %wf = llvm.mlir.addressof @w_full : !llvm.ptr
    %wr = llvm.mlir.addressof @w_reduce : !llvm.ptr
    %vf = layout.constant @MOTION_FULL
    %vr = layout.constant @MOTION_REDUCED
    %r = func.call @two_way(%ctx, %k, %n, %p, %u, %wf, %vf, %wr, %vr) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @sh_cmd_wallpaper(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %name = llvm.mlir.addressof @n_wallpaper : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %show = arith.cmpi eq, %argc, %c1 : i64
    %one = arith.cmpi eq, %argc, %c2 : i64
    cf.cond_br %show, ^print, ^arg
  ^arg:
    cf.cond_br %one, ^which, ^usage
  ^which:
    %wd = llvm.mlir.addressof @w_default : !llvm.ptr
    %isd = llvm.call @sh_arg_is(%ctx, %c1, %wd) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    cf.cond_br %isd, ^reset, ^object
  ^reset:
    %e0 = llvm.call @wallpaper_reset() : () -> i64
    cf.br ^done(%e0 : i64)
  ^object:
    %a = llvm.call @sh_arg(%ctx, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %al = llvm.call @sh_arglen(%ctx, %c1) : (!llvm.ptr, i64) -> i64
    %v = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %pe = llvm.call @sh_parse_u64(%a, %al, %v) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %id = llvm.load %v : !llvm.ptr -> i64
    %perr = arith.cmpi ne, %pe, %c0 : i64
    %zero = arith.cmpi eq, %id, %c0 : i64
    %bad = arith.ori %perr, %zero : i1
    cf.cond_br %bad, ^usage, ^set
  ^set:
    %e1 = llvm.call @wallpaper_set_object(%id) : (i64) -> i64
    cf.br ^done(%e1 : i64)
  ^done(%e: i64):
    %ok = arith.cmpi eq, %e, %c0 : i64
    cf.cond_br %ok, ^print, ^fail
  ^fail:
    %f = llvm.call @sh_fail(%ctx, %name, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %f : i64
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_wallpaper : !llvm.ptr
    %ur = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ur : i64
  ^print:
    %k = layout.constant @SET_WALLPAPER
    %cur = llvm.call @settings_get(%k) : (i64) -> i64
    %pre = llvm.mlir.addressof @o_wall : !llvm.ptr
    %dflt = arith.cmpi eq, %cur, %c0 : i64
    scf.if %dflt {
      %wdf = llvm.mlir.addressof @w_default : !llvm.ptr
      %x = func.call @line(%ctx, %pre, %wdf) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    } else {
      %ox = llvm.mlir.addressof @o_0x : !llvm.ptr
      %x0 = llvm.call @sh_puts(%ctx, %pre) : (!llvm.ptr, !llvm.ptr) -> i64
      %x1 = llvm.call @sh_puts(%ctx, %ox) : (!llvm.ptr, !llvm.ptr) -> i64
      %x2 = llvm.call @sh_puthex(%ctx, %cur) : (!llvm.ptr, i64) -> i64
      %nl = llvm.mlir.addressof @o_nl : !llvm.ptr
      %x3 = llvm.call @sh_puts(%ctx, %nl) : (!llvm.ptr, !llvm.ptr) -> i64
    }
    return %c0 : i64
  }

  func.func @sh_cmd_tz(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %name = llvm.mlir.addressof @n_tz : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %show = arith.cmpi eq, %argc, %c1 : i64
    %one = arith.cmpi eq, %argc, %c2 : i64
    cf.cond_br %show, ^print, ^arg
  ^arg:
    cf.cond_br %one, ^set, ^usage
  ^set:
    %wu = llvm.mlir.addressof @w_utc : !llvm.ptr
    %isu = llvm.call @sh_arg_is(%ctx, %c1, %wu) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a = llvm.call @sh_arg(%ctx, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %al = llvm.call @sh_arglen(%ctx, %c1) : (!llvm.ptr, i64) -> i64
    %utc = llvm.mlir.addressof @s_utc0 : !llvm.ptr
    %s = arith.select %isu, %utc, %a : !llvm.ptr
    %n = arith.select %isu, %c4, %al : i64
    %e = llvm.call @settings_set_tz(%s, %n) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    cf.cond_br %ok, ^print, ^fail(%e : i64)
  ^fail(%err: i64):
    %f = llvm.call @sh_fail(%ctx, %name, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %f : i64
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_tz : !llvm.ptr
    %ur = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ur : i64
  ^print:
    %max = layout.constant @SETTINGS_TZ_MAX
    %buf = llvm.alloca %max x i8 : (i64) -> !llvm.ptr
    %len = llvm.call @settings_tz_string(%buf, %max) : (!llvm.ptr, i64) -> i64
    %pre = llvm.mlir.addressof @o_tz : !llvm.ptr
    %nl = llvm.mlir.addressof @o_nl : !llvm.ptr
    %x0 = llvm.call @sh_puts(%ctx, %pre) : (!llvm.ptr, !llvm.ptr) -> i64
    %stored = arith.cmpi sgt, %len, %c0 : i64
    scf.if %stored {
      %x1 = llvm.call @sh_write(%ctx, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    } else {
      %key = llvm.mlir.addressof @k_tz : !llvm.ptr
      %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %v = llvm.call @boot_arg(%key, %c2, %lp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %has = llvm.icmp "ne" %v, %z : !llvm.ptr
      scf.if %has {
        %vl = llvm.load %lp : !llvm.ptr -> i64
        %x2 = llvm.call @sh_write(%ctx, %v, %vl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %ob = llvm.mlir.addressof @o_boot : !llvm.ptr
        %x3 = llvm.call @sh_puts(%ctx, %ob) : (!llvm.ptr, !llvm.ptr) -> i64
      } else {
        %ou = llvm.mlir.addressof @o_utc : !llvm.ptr
        %x4 = llvm.call @sh_puts(%ctx, %ou) : (!llvm.ptr, !llvm.ptr) -> i64
      }
    }
    %x5 = llvm.call @sh_puts(%ctx, %nl) : (!llvm.ptr, !llvm.ptr) -> i64
    return %c0 : i64
  }

  func.func @sh_cmd_passwd(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %name = llvm.mlir.addressof @n_passwd : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %none = arith.cmpi eq, %argc, %c1 : i64
    cf.cond_br %none, ^ask, ^opt
  ^opt:
    %c2 = arith.constant 2 : i64
    %one = arith.cmpi eq, %argc, %c2 : i64
    %wd = llvm.mlir.addressof @w_remove : !llvm.ptr
    %isd = llvm.call @sh_arg_is(%ctx, %c1, %wd) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %rm = arith.andi %one, %isd : i1
    cf.cond_br %rm, ^remove, ^usage
  ^remove:
    %z = llvm.mlir.zero : !llvm.ptr
    %er = llvm.call @lock_set_password(%z, %c0) : (!llvm.ptr, i64) -> i64
    %rok = arith.cmpi eq, %er, %c0 : i64
    cf.cond_br %rok, ^removed, ^rmfail
  ^removed:
    %orm = llvm.mlir.addressof @o_removed : !llvm.ptr
    %xr = llvm.call @sh_puts(%ctx, %orm) : (!llvm.ptr, !llvm.ptr) -> i64
    return %c0 : i64
  ^rmfail:
    %fr = llvm.call @sh_fail(%ctx, %name, %er) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %fr : i64
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_passwd : !llvm.ptr
    %ur = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ur : i64
  ^ask:
    %max = layout.constant @LOCK_PW_MAX
    %a = llvm.alloca %max x i8 : (i64) -> !llvm.ptr
    %b = llvm.alloca %max x i8 : (i64) -> !llvm.ptr
    %pn = llvm.mlir.addressof @p_new : !llvm.ptr
    %pa = llvm.mlir.addressof @p_again : !llvm.ptr
    %na = llvm.call @sh_read_secret(%ctx, %pn, %a, %max) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %aok = arith.cmpi sge, %na, %c0 : i64
    %nb = scf.if %aok -> (i64) {
      %x = llvm.call @sh_read_secret(%ctx, %pa, %b, %max) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %na : i64
    }
    %bok = arith.cmpi sge, %nb, %c0 : i64
    %r = scf.if %bok -> (i64) {
      %samelen = arith.cmpi eq, %na, %nb : i64
      // Equal lengths and equal bytes (both buffers hold at least na
      // bytes, LOCK_PW_MAX each).
      %eqn = llvm.call @ct_memeq(%a, %b, %na) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %eqnb = arith.cmpi eq, %eqn, %c1 : i64
      %same = arith.andi %samelen, %eqnb : i1
      %ea = arith.cmpi eq, %na, %c0 : i64
      %eb = arith.cmpi eq, %nb, %c0 : i64
      %empty = arith.ori %ea, %eb : i1
      %res = scf.if %empty -> (i64) {
        %oe = llvm.mlir.addressof @o_empty : !llvm.ptr
        %x = llvm.call @sh_puts(%ctx, %oe) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %c1 : i64
      } else {
      %res0 = scf.if %same -> (i64) {
        %e = llvm.call @lock_set_password(%a, %na) : (!llvm.ptr, i64) -> i64
        %ok = arith.cmpi eq, %e, %c0 : i64
        %rr = scf.if %ok -> (i64) {
          %os = llvm.mlir.addressof @o_set : !llvm.ptr
          %x = llvm.call @sh_puts(%ctx, %os) : (!llvm.ptr, !llvm.ptr) -> i64
          scf.yield %c0 : i64
        } else {
          %f = llvm.call @sh_fail(%ctx, %name, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        }
        scf.yield %rr : i64
      } else {
        %od = llvm.mlir.addressof @o_differ : !llvm.ptr
        %x = llvm.call @sh_puts(%ctx, %od) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %c1 : i64
      }
      scf.yield %res0 : i64
      }
      scf.yield %res : i64
    } else {
      %f = llvm.call @sh_fail(%ctx, %name, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    }
    llvm.call @ct_wipe(%a, %max) : (!llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%b, %max) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }
}
