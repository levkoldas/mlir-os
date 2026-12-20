// Lock screen and boot greeter (docs/DESIGN.md "Lock screen / greeter"), and
// the lock password's stored record and its verification.
//
// Greeter: two layers of the compositor at DESK_Z_LOCK (the desktop's
// top band): a full-display layer with MATERIAL_FROST (the wallpaper
// blurred once and tinted with TH_VIBRANCY, render/frost.mlir: no frame
// blurs) carrying the clock (Display size, Geist Mono, "%H:%M" of
// desk_time_ns in the zone settings_tz gives; "--:--" without a wall
// clock), the date below it (Title, "%A, %-d %B") and a hint line
// (Caption: "Press Return to unlock" without a password, "Enter
// password", "Checking…", "Wrong password" / "Unlock failed" in
// TH_CRITICAL while that holds), and the password field's own layer
// (TH_NOTIF_W x TH_LAUNCHER_ROW, the TH_CONTROL fill with TH_R_CONTROL
// corners, one dot per entered code point up to LOCK_DOTS_MAX, a
// TH_ACCENT caret after them, dots dimmed to TH_INK3 while checking).
// Showing locks the desktop and takes the hub's grab in one step
// (desk_lock: any other component's grab is taken away, and none can
// come between):
// typed text appends to the password (control characters dropped),
// BackSpace removes the last code point, Escape clears, Return checks.  The check runs in the lock's own
// task (lock_check_password: one Argon2id at the stored parameters
// whatever was typed, then a constant-time compare, so the only timing
// is the KDF's); a match, or no password at all, unlocks (a password
// record the store cannot read now is not "none": the greeter asks for
// a password and every check shows "Unlock failed"): the grab and
// the lock are released and both layers fade to opacity 0 over
// TH_MS_WINDOW_CLOSE (ease-out-quint) and hide, their surfaces released
// once both landed.  A wrong password shakes the field layer (a
// translate animation of LOCK_SHAKE_STEPS steps of TH_MS_MICRO / 2: 3
// cycles of +-TH_SP_SM, back to its place, the next step issued when one
// lands) after clearing the entered password at once.  The clock wakes
// the task only at minute boundaries while the greeter is shown (one
// exact timer at the boundary of desk_time_ns, cancelled on unlock) and commits only when the shown
// minute changes; nothing else runs while the greeter is idle or hidden.
// A display change (DESK_EV_DISPLAY) or a scheme change (the grab's scheme
// callback) builds both layers again and swaps them in
// (compositor_layer_swap, then placed at the new size), so no frame of a
// locked desktop lacks the greeter.  Showing locks and grabs first: a
// greeter that cannot be built (memory, compositor layers) never leaves
// the desktop open; the failure is printed and the build retried every
// LOCK_RETRY_NS while locked (a failed rebuild stretches the old layer
// over the display meanwhile).  The frost layer has COMP_STYLE_FILL: the
// compositor keeps it at the display's size itself, in the rebuild's own
// tick, so a grown display is covered from its first frame.  lock_start returns after the first show.
//   lock_start() -> 0 | -EBUSY | -ENOMEM (no task) | desk_bind / desk_listen /
//       launcher_action_add errors: the lock task, Super+L (desk_bind
//       UI_MOD_META + l), the launcher's "Lock Screen" action (id "lock"),
//       then the greeter, shown before it returns (the desktop's first
//       frame); kmain, after
//       desktop_boot and launcher_start
//   lock_now() -> 0 | -ENODEV (not started): shows the greeter (no-op
//       while shown); any task (the launcher's "Lock screen" action)
//   lock_state(out) -> 0 | -ENODEV (not started): out[LOCK_ST_WORDS] =
//       {shown, hint (LOCK_H_*), code points entered, minute timer armed,
//       greeter surfaces held, settled: shown, built and placed, the lock
//       task idle with no work pending and no shake step running (every
//       commit of the greeter's current state made, so a compositor_report
//       after it reports that state)}; any task, O(password)
//   lock_clock_text(t_ns, clk, date, lens, into) -> minute | -1: the
//       greeter's clock and date for civil time t_ns (desk_time_ns) into
//       clk / date (64 bytes each), their lengths at lens[0..1] and the
//       nanoseconds into the minute at *into: "%H:%M" and "%A, %-d %B" in
//       the settings' zone and the unix minute, or with t_ns < 0 (no wall
//       clock) "--:--", an empty date and -1.  Every build of the greeter
//       places both texts, the placeholder too.
// Every hub callback (keys, text, scheme, display, Super+L) only edits
// the password buffer under its spinlock and pokes the task.  State:
// @lock_ui (guest/layout/lock.mlir), one static instance.
//
// Password record:
// The password is kept as an Argon2id hash (RFC 9106; crypto/argon2.mlir)
// in the PHC string format (P-H-C/phc-string-format, the encoding of the
// Argon2 reference implementation's encoding.c, also used by libsodium
// and passlib):
//   $argon2id$v=19$m=<KiB>,t=<passes>,p=<lanes>$<salt>$<tag>
// the numbers in decimal without leading zeros or sign, salt (16 bytes)
// and tag (32 bytes) in unpadded standard Base64 (RFC 4648 §4 alphabet,
// "=" stripped: 22 and 43 characters), at most 128 bytes, stored in the
// desktop settings (desktop/settings.mlir SET_PASSWORD).  A new password
// gets a fresh random salt (crypto/rng.mlir) and the parameters
// LOCK_KDF_M_KIB / _T / _P (RFC 9106 §4's second recommended option:
// 64 MiB, t = 3, p = 4; the lanes fill in parallel, test_lock_kdf_bench);
// a check recomputes the tag with the record's own parameters, so they
// can change without invalidating stored passwords.  Following OWASP's
// Password Storage Cheat Sheet, the comparison of tags is constant time
// (crypto/ct.mlir ct_memeq: no early exit) and the work before it does
// not depend on the password's content (Argon2id's cost is fixed by m, t,
// p), and every secret copy this module makes (the computed tag, the
// decoded record, the encoded string on the stack) is wiped with ct_wipe
// before returning.  The caller owns and wipes the password bytes.
//
// API:
//   lock_phc_encode(rec, out, cap) -> n | -EMSGSIZE (cap too small) |
//       -EINVAL (a parameter above 2^32 - 1): the PHC string of @lock_phc
//       rec (guest/layout/lock.mlir)
//   lock_phc_decode(str, len, rec) -> 0 | -EINVAL: parses a PHC string of
//       exactly the form above: algorithm argon2id, version 19, m >= 8 p,
//       t >= 1, 1 <= p < 2^24, all below 2^32, canonical Base64 of exactly
//       16 and 32 bytes; anything else (another order, extra fields, a
//       secret or data field, trailing bytes) is -EINVAL
//   lock_set_password(pw, len) -> 0 | -EINVAL (len > LOCK_PW_MAX) |
//       -ENOMEM | settings_set_password's errors: hashes and stores a new
//       password; len 0 removes the password
//   lock_check_password(pw, len) -> 1 (matches) | 0 (does not) | -ENOENT
//       (no password set) | -EINVAL (len > LOCK_PW_MAX, or the stored
//       record does not decode) | -ENOMEM | settings_password's error
//       (the stored record cannot be read now)
// Costs: encode / decode O(record); set and check one Argon2id (O(t m)
// compressions over m KiB of pages, about 42 ms at the defaults on 4
// vCPUs: test_lock_kdf_bench) plus, for set, one settings put.  Safe from
// any task that may block.
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @b64_encode(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @b64_decode(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @ct_memeq(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @ct_wipe(!llvm.ptr, i64)
  llvm.func @argon2id(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @settings_password(!llvm.ptr, i64) -> i64
  llvm.func @settings_set_password(!llvm.ptr, i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  llvm.func @ui_key_lookup(!llvm.ptr, i64) -> i64
  llvm.func @theme_color(i64) -> i64
  llvm.func @text_measure(i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_add_text(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_text(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @scene_set_origin(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @scene_set_color(!llvm.ptr, i64, i64) -> i64
  llvm.func @scene_set_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_round_rect(!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @surf_new_scene(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @surf_commit_scene(!llvm.ptr) -> i64
  llvm.func @surf_release(!llvm.ptr)
  llvm.func @compositor_layer_show(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @compositor_layer_hide(!llvm.ptr) -> i64
  llvm.func @compositor_layer_state(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_layer_animate(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_display(!llvm.ptr) -> i64
  llvm.func @compositor_layer_swap(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_time_ns() -> i64
  llvm.func @chrome_time(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @desk_time_frozen() -> i1
  llvm.func @desk_lock(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_unlock(!llvm.ptr) -> i64
  llvm.func @desk_bind(i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @launcher_action_add(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.mlir.global internal constant @a_id("lock\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @a_label("Lock Screen\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @a_syn("Super+L\00") {alignment = 1 : i64}
  llvm.func @desk_listen(!llvm.ptr, !llvm.ptr) -> i64

  llvm.mlir.global internal constant @phc_head("$argon2id$v=") {alignment = 1 : i64}
  llvm.mlir.global internal constant @phc_m("$m=") {alignment = 1 : i64}
  llvm.mlir.global internal constant @phc_t(",t=") {alignment = 1 : i64}
  llvm.mlir.global internal constant @phc_p(",p=") {alignment = 1 : i64}
  llvm.mlir.global internal constant @phc_sep("$") {alignment = 1 : i64}
  llvm.mlir.global internal constant @phc_pad("==") {alignment = 1 : i64}

  // Bytes of the encoded string buffer (the longest record is 128 bytes;
  // fmt_u64 writes a NUL after its digits).
  func.func private @strbuf() -> i64 {
    %n = arith.constant 160 : i64
    return %n : i64
  }

  //===-- encoding ----------------------------------------------------------===//

  // Appends n bytes at p to buf at pos (buf has room: strbuf).
  func.func private @put(%buf: !llvm.ptr, %pos: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %d = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cp = llvm.call @memcpy(%d, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r = arith.addi %pos, %n : i64
    return %r : i64
  }

  // Appends v in decimal.
  func.func private @put_dec(%buf: !llvm.ptr, %pos: i64, %v: i64) -> i64 {
    %c10 = arith.constant 10 : i64
    %cap = func.call @strbuf() : () -> i64
    %room = arith.subi %cap, %pos : i64
    %d = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n = llvm.call @fmt_u64(%d, %room, %v, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    %r = arith.addi %pos, %n : i64
    return %r : i64
  }

  // Appends the unpadded Base64 of n bytes at p (n = 16 or 32).
  func.func private @put_b64(%buf: !llvm.ptr, %pos: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c48 = arith.constant 48 : i64
    %eq = arith.constant 61 : i8
    %tmp = llvm.alloca %c48 x i8 : (i64) -> !llvm.ptr
    %k = llvm.call @b64_encode(%p, %n, %tmp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    // Strip the '=' padding (at most two).
    %keep = scf.while (%m = %k) : (i64) -> i64 {
      %pos0 = arith.cmpi sgt, %m, %c0 : i64
      %pad = scf.if %pos0 -> (i1) {
        %i = arith.subi %m, %c1 : i64
        %q = llvm.getelementptr %tmp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ch = llvm.load %q : !llvm.ptr -> i8
        %is = arith.cmpi eq, %ch, %eq : i8
        scf.yield %is : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%pad) %m : i64
    } do {
    ^bb0(%m: i64):
      %m1 = arith.subi %m, %c1 : i64
      scf.yield %m1 : i64
    }
    %r = func.call @put(%buf, %pos, %tmp, %keep) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @ct_wipe(%tmp, %c48) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  func.func @lock_phc_encode(%rec: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c12 = arith.constant 12 : i64
    %einval = arith.constant -22 : i64
    %emsgsize = arith.constant -90 : i64
    %u32 = layout.constant @LOCK_U32_MAX
    %ver = layout.load %rec, @lock_phc::@version : !llvm.ptr -> i64
    %m = layout.load %rec, @lock_phc::@m : !llvm.ptr -> i64
    %t = layout.load %rec, @lock_phc::@t : !llvm.ptr -> i64
    %p = layout.load %rec, @lock_phc::@p : !llvm.ptr -> i64
    %a = arith.cmpi ule, %ver, %u32 : i64
    %b = arith.cmpi ule, %m, %u32 : i64
    %c = arith.cmpi ule, %t, %u32 : i64
    %d = arith.cmpi ule, %p, %u32 : i64
    %ab = arith.andi %a, %b : i1
    %cd = arith.andi %c, %d : i1
    %ok = arith.andi %ab, %cd : i1
    cf.cond_br %ok, ^enc, ^out(%einval : i64)
  ^enc:
    %bn = func.call @strbuf() : () -> i64
    %buf = llvm.alloca %bn x i8 : (i64) -> !llvm.ptr
    %head = llvm.mlir.addressof @phc_head : !llvm.ptr
    %sm = llvm.mlir.addressof @phc_m : !llvm.ptr
    %st = llvm.mlir.addressof @phc_t : !llvm.ptr
    %sp = llvm.mlir.addressof @phc_p : !llvm.ptr
    %sep = llvm.mlir.addressof @phc_sep : !llvm.ptr
    %saltn = layout.constant @LOCK_SALT
    %tagn = layout.constant @LOCK_TAG
    %salt = layout.addr %rec, @lock_phc::@salt : !llvm.ptr
    %tag = layout.addr %rec, @lock_phc::@tag : !llvm.ptr
    %p0 = func.call @put(%buf, %c0, %head, %c12) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %p1 = func.call @put_dec(%buf, %p0, %ver) : (!llvm.ptr, i64, i64) -> i64
    %p2 = func.call @put(%buf, %p1, %sm, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %p3 = func.call @put_dec(%buf, %p2, %m) : (!llvm.ptr, i64, i64) -> i64
    %p4 = func.call @put(%buf, %p3, %st, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %p5 = func.call @put_dec(%buf, %p4, %t) : (!llvm.ptr, i64, i64) -> i64
    %p6 = func.call @put(%buf, %p5, %sp, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %p7 = func.call @put_dec(%buf, %p6, %p) : (!llvm.ptr, i64, i64) -> i64
    %p8 = func.call @put(%buf, %p7, %sep, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %p9 = func.call @put_b64(%buf, %p8, %salt, %saltn) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %p10 = func.call @put(%buf, %p9, %sep, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %n = func.call @put_b64(%buf, %p10, %tag, %tagn) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %fits = arith.cmpi sle, %n, %cap : i64
    scf.if %fits {
      %cp = llvm.call @memcpy(%out, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    llvm.call @ct_wipe(%buf, %bn) : (!llvm.ptr, i64) -> ()
    %r = arith.select %fits, %n, %emsgsize : i64
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  //===-- decoding ----------------------------------------------------------===//

  // Byte i of s (i < len).
  func.func private @at(%s: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %p : !llvm.ptr -> i8
    %v = arith.extui %b : i8 to i64
    return %v : i64
  }

  // pos + n when s[pos, pos + n) is the n bytes at lit, else -1 (also for
  // pos -1).
  func.func private @expect(%s: !llvm.ptr, %len: i64, %pos: i64, %lit: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %live = arith.cmpi sge, %pos, %c0 : i64
    %end = arith.addi %pos, %n : i64
    %room = arith.cmpi sle, %end, %len : i64
    %go = arith.andi %live, %room : i1
    %r = scf.if %go -> (i64) {
      %t = arith.constant true
      %eq = scf.for %i = %c0 to %n step %c1 iter_args(%ok = %t) -> (i1) : i64 {
        %j = arith.addi %pos, %i : i64
        %a = func.call @at(%s, %j) : (!llvm.ptr, i64) -> i64
        %b = func.call @at(%lit, %i) : (!llvm.ptr, i64) -> i64
        %same = arith.cmpi eq, %a, %b : i64
        %ok2 = arith.andi %ok, %same : i1
        scf.yield %ok2 : i1
      }
      %v = arith.select %eq, %end, %cm1 : i64
      scf.yield %v : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // A decimal number without sign or leading zero, at most 2^32 - 1, at
  // s[pos..] into *out: the position after it, or -1.
  func.func private @dec(%s: !llvm.ptr, %len: i64, %pos: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %c57 = arith.constant 57 : i64
    %cm1 = arith.constant -1 : i64
    %u32 = layout.constant @LOCK_U32_MAX
    %live = arith.cmpi sge, %pos, %c0 : i64
    cf.cond_br %live, ^scan, ^out(%cm1 : i64)
  ^scan:
    // Digits while they last and the value stays below 2^32.
    %r:3 = scf.while (%i = %pos, %v = %c0, %ok = %live) : (i64, i64, i1) -> (i64, i64, i1) {
      %in = arith.cmpi slt, %i, %len : i64
      %dig = scf.if %in -> (i1) {
        %ch = func.call @at(%s, %i) : (!llvm.ptr, i64) -> i64
        %a = arith.cmpi sge, %ch, %c48 : i64
        %b = arith.cmpi sle, %ch, %c57 : i64
        %d = arith.andi %a, %b : i1
        scf.yield %d : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %more = arith.andi %dig, %ok : i1
      scf.condition(%more) %i, %v, %ok : i64, i64, i1
    } do {
    ^bb0(%i: i64, %v: i64, %ok: i1):
      %ch = func.call @at(%s, %i) : (!llvm.ptr, i64) -> i64
      %d = arith.subi %ch, %c48 : i64
      %v10 = arith.muli %v, %c10 : i64
      %nv = arith.addi %v10, %d : i64
      %small = arith.cmpi ule, %nv, %u32 : i64
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %nv, %small : i64, i64, i1
    }
    %n = arith.subi %r#0, %pos : i64
    %some = arith.cmpi sgt, %n, %c0 : i64
    %one = arith.cmpi eq, %n, %c1 : i64
    %first = scf.if %some -> (i64) {
      %ch = func.call @at(%s, %pos) : (!llvm.ptr, i64) -> i64
      scf.yield %ch : i64
    } else {
      scf.yield %c0 : i64
    }
    %nz = arith.cmpi ne, %first, %c48 : i64
    %canon = arith.ori %one, %nz : i1
    %g0 = arith.andi %some, %canon : i1
    %good = arith.andi %g0, %r#2 : i1
    scf.if %good {
      llvm.store %r#1, %out : i64, !llvm.ptr
    }
    %res = arith.select %good, %r#0, %cm1 : i64
    cf.br ^out(%res : i64)
  ^out(%e: i64):
    return %e : i64
  }

  // The canonical unpadded Base64 of exactly want bytes (want = 16 or 32:
  // 22 or 43 characters) at s[pos, pos + chars) into out: true when it
  // decodes.
  func.func private @b64_exact(%s: !llvm.ptr, %pos: i64, %chars: i64, %want: i64, %out: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c48 = arith.constant 48 : i64
    // 4 ceil(want / 3) characters padded, of which chars are given.
    %w2 = arith.addi %want, %c2 : i64
    %q = arith.divui %w2, %c3 : i64
    %padded = arith.muli %q, %c4 : i64
    %r0 = arith.remui %want, %c3 : i64
    %npad0 = arith.subi %c3, %r0 : i64
    %full = arith.cmpi eq, %r0, %c0 : i64
    %npad = arith.select %full, %c0, %npad0 : i64
    %need = arith.subi %padded, %npad : i64
    %exact = arith.cmpi eq, %chars, %need : i64
    %r = scf.if %exact -> (i1) {
      %buf = llvm.alloca %c48 x i8 : (i64) -> !llvm.ptr
      %tmp = llvm.alloca %c48 x i8 : (i64) -> !llvm.ptr
      %src = llvm.getelementptr %s[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cp = llvm.call @memcpy(%buf, %src, %chars) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %pp = llvm.mlir.addressof @phc_pad : !llvm.ptr
      %pd = llvm.getelementptr %buf[%chars] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cp2 = llvm.call @memcpy(%pd, %pp, %npad) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %n = llvm.call @b64_decode(%buf, %padded, %tmp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %n, %want : i64
      scf.if %ok {
        %cp3 = llvm.call @memcpy(%out, %tmp, %want) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      llvm.call @ct_wipe(%buf, %c48) : (!llvm.ptr, i64) -> ()
      llvm.call @ct_wipe(%tmp, %c48) : (!llvm.ptr, i64) -> ()
      scf.yield %ok : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // The index of the first '$' at or after pos in s[0, len), or len.
  func.func private @seg_end(%s: !llvm.ptr, %len: i64, %pos: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %dollar = arith.constant 36 : i64
    %r = scf.while (%i = %pos) : (i64) -> i64 {
      %in = arith.cmpi slt, %i, %len : i64
      %go = scf.if %in -> (i1) {
        %ch = func.call @at(%s, %i) : (!llvm.ptr, i64) -> i64
        %no = arith.cmpi ne, %ch, %dollar : i64
        scf.yield %no : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    return %r : i64
  }

  func.func @lock_phc_decode(%s: !llvm.ptr, %len: i64, %rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %p24 = arith.constant 16777216 : i64
    %einval = arith.constant -22 : i64
    %head = llvm.mlir.addressof @phc_head : !llvm.ptr
    %sm = llvm.mlir.addressof @phc_m : !llvm.ptr
    %st = llvm.mlir.addressof @phc_t : !llvm.ptr
    %sp = llvm.mlir.addressof @phc_p : !llvm.ptr
    %sep = llvm.mlir.addressof @phc_sep : !llvm.ptr
    %pv = layout.addr %rec, @lock_phc::@version : !llvm.ptr
    %pm = layout.addr %rec, @lock_phc::@m : !llvm.ptr
    %pt = layout.addr %rec, @lock_phc::@t : !llvm.ptr
    %pp = layout.addr %rec, @lock_phc::@p : !llvm.ptr
    %q0 = func.call @expect(%s, %len, %c0, %head, %c12) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %q1 = func.call @dec(%s, %len, %q0, %pv) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %q2 = func.call @expect(%s, %len, %q1, %sm, %c3) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %q3 = func.call @dec(%s, %len, %q2, %pm) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %q4 = func.call @expect(%s, %len, %q3, %st, %c3) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %q5 = func.call @dec(%s, %len, %q4, %pt) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %q6 = func.call @expect(%s, %len, %q5, %sp, %c3) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %q7 = func.call @dec(%s, %len, %q6, %pp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %q8 = func.call @expect(%s, %len, %q7, %sep, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %parsed = arith.cmpi sge, %q8, %c0 : i64
    cf.cond_br %parsed, ^params, ^out(%einval : i64)
  ^params:
    %ver = llvm.load %pv : !llvm.ptr -> i64
    %m = llvm.load %pm : !llvm.ptr -> i64
    %t = llvm.load %pt : !llvm.ptr -> i64
    %p = llvm.load %pp : !llvm.ptr -> i64
    %want = layout.constant @ARGON2_VERSION
    %v1 = arith.cmpi eq, %ver, %want : i64
    %v2 = arith.cmpi sge, %t, %c1 : i64
    %v3 = arith.cmpi sge, %p, %c1 : i64
    %v4 = arith.cmpi slt, %p, %p24 : i64
    %p8 = arith.muli %p, %c8 : i64
    %v5 = arith.cmpi sge, %m, %p8 : i64
    %a0 = arith.andi %v1, %v2 : i1
    %a1 = arith.andi %a0, %v3 : i1
    %a2 = arith.andi %a1, %v4 : i1
    %a3 = arith.andi %a2, %v5 : i1
    cf.cond_br %a3, ^salt, ^out(%einval : i64)
  ^salt:
    %saltn = layout.constant @LOCK_SALT
    %tagn = layout.constant @LOCK_TAG
    %salt = layout.addr %rec, @lock_phc::@salt : !llvm.ptr
    %tag = layout.addr %rec, @lock_phc::@tag : !llvm.ptr
    %se = func.call @seg_end(%s, %len, %q8) : (!llvm.ptr, i64, i64) -> i64
    %sc = arith.subi %se, %q8 : i64
    %sok = func.call @b64_exact(%s, %q8, %sc, %saltn, %salt) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i1
    %q9 = func.call @expect(%s, %len, %se, %sep, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %has = arith.cmpi sge, %q9, %c0 : i64
    %s1 = arith.andi %sok, %has : i1
    cf.cond_br %s1, ^tag(%q9 : i64), ^out(%einval : i64)
  ^tag(%tp: i64):
    // The tag runs to the end: a further '$' is not Base64 and fails.
    %tc = arith.subi %len, %tp : i64
    %tok = func.call @b64_exact(%s, %tp, %tc, %tagn, %tag) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i1
    %r = arith.select %tok, %c0, %einval : i64
    cf.br ^out(%r : i64)
  ^out(%e: i64):
    return %e : i64
  }

  //===-- passwords ---------------------------------------------------------===//

  // The Argon2id tag of password pw with rec's parameters and salt into
  // out (LOCK_TAG bytes).  0 | -EINVAL | -ENOMEM.
  func.func private @hash(%rec: !llvm.ptr, %pw: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %tagn = layout.constant @LOCK_TAG
    %saltn = layout.constant @LOCK_SALT
    %pmin = layout.constant @ARGON2_PAR_MIN
    %m = layout.load %rec, @lock_phc::@m : !llvm.ptr -> i64
    %t = layout.load %rec, @lock_phc::@t : !llvm.ptr -> i64
    %p = layout.load %rec, @lock_phc::@p : !llvm.ptr -> i64
    %salt = layout.addr %rec, @lock_phc::@salt : !llvm.ptr
    %r = llvm.call @argon2id(%out, %tagn, %pw, %len, %salt, %saltn, %z, %c0, %z, %c0, %m, %t, %p, %pmin) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func private @len_ok(%len: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %max = layout.constant @LOCK_PW_MAX
    %a = arith.cmpi sge, %len, %c0 : i64
    %b = arith.cmpi sle, %len, %max : i64
    %r = arith.andi %a, %b : i1
    return %r : i1
  }

  func.func @lock_set_password(%pw: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = func.call @len_ok(%len) : (i64) -> i1
    cf.cond_br %ok, ^which, ^out(%einval : i64)
  ^which:
    %none = arith.cmpi eq, %len, %c0 : i64
    cf.cond_br %none, ^remove, ^hash
  ^remove:
    %e0 = llvm.call @settings_set_password(%z, %c0) : (!llvm.ptr, i64) -> i64
    cf.br ^out(%e0 : i64)
  ^hash:
    %rsz = layout.size @lock_phc
    %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ver = layout.constant @ARGON2_VERSION
    %m = layout.constant @LOCK_KDF_M_KIB
    %t = layout.constant @LOCK_KDF_T
    %p = layout.constant @LOCK_KDF_P
    layout.store %ver, %rec, @lock_phc::@version : i64, !llvm.ptr
    layout.store %m, %rec, @lock_phc::@m : i64, !llvm.ptr
    layout.store %t, %rec, @lock_phc::@t : i64, !llvm.ptr
    layout.store %p, %rec, @lock_phc::@p : i64, !llvm.ptr
    %salt = layout.addr %rec, @lock_phc::@salt : !llvm.ptr
    %tag = layout.addr %rec, @lock_phc::@tag : !llvm.ptr
    %saltn = layout.constant @LOCK_SALT
    llvm.call @rng_bytes(%salt, %saltn) : (!llvm.ptr, i64) -> ()
    %h = func.call @hash(%rec, %pw, %len, %tag) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %hok = arith.cmpi eq, %h, %c0 : i64
    %r = scf.if %hok -> (i64) {
      %bn = func.call @strbuf() : () -> i64
      %buf = llvm.alloca %bn x i8 : (i64) -> !llvm.ptr
      %n = func.call @lock_phc_encode(%rec, %buf, %bn) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %e = llvm.call @settings_set_password(%buf, %n) : (!llvm.ptr, i64) -> i64
      llvm.call @ct_wipe(%buf, %bn) : (!llvm.ptr, i64) -> ()
      scf.yield %e : i64
    } else {
      scf.yield %h : i64
    }
    llvm.call @ct_wipe(%rec, %rsz) : (!llvm.ptr, i64) -> ()
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @lock_check_password(%pw: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %ok = func.call @len_ok(%len) : (i64) -> i1
    cf.cond_br %ok, ^load, ^out(%einval : i64)
  ^load:
    %bn = func.call @strbuf() : () -> i64
    %buf = llvm.alloca %bn x i8 : (i64) -> !llvm.ptr
    %rsz = layout.size @lock_phc
    %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tagn = layout.constant @LOCK_TAG
    %mine = llvm.alloca %tagn x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %n = llvm.call @settings_password(%buf, %bn) : (!llvm.ptr, i64) -> i64
    %unset = arith.cmpi eq, %n, %c0 : i64
    %failed = arith.cmpi slt, %n, %c0 : i64
    %r = scf.if %unset -> (i64) {
      scf.yield %enoent : i64
    } else {
      %r1 = scf.if %failed -> (i64) {
        scf.yield %n : i64
      } else {
        %d = func.call @lock_phc_decode(%buf, %n, %rec) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %dok = arith.cmpi eq, %d, %c0 : i64
        %r2 = scf.if %dok -> (i64) {
          %h = func.call @hash(%rec, %pw, %len, %mine) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
          %hok = arith.cmpi eq, %h, %c0 : i64
          %r3 = scf.if %hok -> (i64) {
            %tag = layout.addr %rec, @lock_phc::@tag : !llvm.ptr
            %eq = llvm.call @ct_memeq(%mine, %tag, %tagn) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            scf.yield %eq : i64
          } else {
            scf.yield %h : i64
          }
          scf.yield %r3 : i64
        } else {
          scf.yield %einval : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r1 : i64
    }
    llvm.call @ct_wipe(%mine, %tagn) : (!llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%rec, %rsz) : (!llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%buf, %bn) : (!llvm.ptr, i64) -> ()
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  //===-- lock screen / greeter ---------------------------------------------===//

  llvm.mlir.global internal @lock_ui_g(dense<0> : tensor<672xi8>) {alignment = 64 : i64} : !llvm.array<672 x i8>
  llvm.mlir.global internal constant @s_press("Press Return to unlock") {alignment = 1 : i64}
  llvm.mlir.global internal constant @s_enter("Enter password") {alignment = 1 : i64}
  llvm.mlir.global internal constant @s_checking("Checking\E2\80\A6") {alignment = 1 : i64}
  llvm.mlir.global internal constant @s_wrong("Wrong password") {alignment = 1 : i64}
  llvm.mlir.global internal constant @s_error("Unlock failed") {alignment = 1 : i64}
  llvm.mlir.global internal constant @s_dash("--:--") {alignment = 1 : i64}
  llvm.mlir.global internal constant @s_dot("\E2\80\A2") {alignment = 1 : i64}
  llvm.mlir.global internal constant @f_clock("%H:%M\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @f_date("%A, %-d %B\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @k_l("l") {alignment = 1 : i64}
  llvm.mlir.global internal constant @k_return("Return") {alignment = 1 : i64}
  llvm.mlir.global internal constant @k_kpenter("KP_Enter") {alignment = 1 : i64}
  llvm.mlir.global internal constant @k_bs("BackSpace") {alignment = 1 : i64}
  llvm.mlir.global internal constant @k_esc("Escape") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_lockfail("lock: failed, error \00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_lnl("\0A\00") {alignment = 1 : i64}

  func.func private @ui() -> !llvm.ptr {
    %g = llvm.mlir.addressof @lock_ui_g : !llvm.ptr
    return %g : !llvm.ptr
  }

  // Marks work for the lock task and wakes it (any task or callback).
  func.func private @poke(%st: !llvm.ptr, %bits: i64) {
    %c0 = arith.constant 0 : i64
    %pp = layout.addr %st, @lock_ui::@pending : !llvm.ptr
    %old = llvm.atomicrmw _or %pp, %bits acq_rel : !llvm.ptr, i64
    %wk = layout.addr %st, @lock_ui::@wake : !llvm.ptr
    work.wake %wk, %c0
    return
  }

  // v logical pixels at the greeter's scale.
  func.func private @sc(%st: !llvm.ptr, %v: i64) -> i64 {
    %s = layout.load %st, @lock_ui::@scale : !llvm.ptr -> i64
    %r = arith.muli %v, %s : i64
    return %r : i64
  }

  // Advance width of str in face at px (0 when it cannot be measured).
  func.func private @text_w(%face: i64, %px: i64, %str: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %e = llvm.call @text_measure(%face, %px, %str, %len, %out) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %w = llvm.load %out : !llvm.ptr -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    %r = arith.select %ok, %w, %c0 : i64
    return %r : i64
  }

  // Text command id of scene s set to str and centred horizontally in w
  // at y.  0 | error.
  func.func private @centre(%s: !llvm.ptr, %id: i64, %str: !llvm.ptr, %len: i64, %face: i64, %px: i64, %w: i64, %y: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %e = llvm.call @scene_set_text(%s, %id, %str, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %tw = func.call @text_w(%face, %px, %str, %len) : (i64, i64, !llvm.ptr, i64) -> i64
    %d = arith.subi %w, %tw : i64
    %x = arith.divsi %d, %c2 : i64
    %o = llvm.call @scene_set_origin(%s, %id, %x, %y) : (!llvm.ptr, i64, i64, i64) -> i64
    %r = arith.minsi %e, %o : i64
    return %r : i64
  }

  func.func @lock_clock_text(%tn: i64, %clk: !llvm.ptr, %date: !llvm.ptr, %lens: !llvm.ptr, %into: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %c60 = arith.constant 60 : i64
    %c64 = arith.constant 64 : i64
    %cm1 = arith.constant -1 : i64
    %giga = arith.constant 1000000000 : i64
    %t = arith.divsi %tn, %giga : i64
    %lp1 = llvm.getelementptr %lens[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %none = arith.cmpi slt, %tn, %c0 : i64
    %r = scf.if %none -> (i64) {
      %dash = llvm.mlir.addressof @s_dash : !llvm.ptr
      %cp = llvm.call @memcpy(%clk, %dash, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      llvm.store %c5, %lens : i64, !llvm.ptr
      llvm.store %c0, %lp1 : i64, !llvm.ptr
      llvm.store %c0, %into : i64, !llvm.ptr
      scf.yield %cm1 : i64
    } else {
      // In the settings' zone (chrome_time: tz_local's error is the
      // call's, then the text is empty).
      %fc = llvm.mlir.addressof @f_clock : !llvm.ptr
      %fd = llvm.mlir.addressof @f_date : !llvm.ptr
      %n1 = llvm.call @chrome_time(%clk, %c64, %fc, %t) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %n2 = llvm.call @chrome_time(%date, %c64, %fd, %t) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %n1c = arith.maxsi %n1, %c0 : i64
      %n2c = arith.maxsi %n2, %c0 : i64
      llvm.store %n1c, %lens : i64, !llvm.ptr
      llvm.store %n2c, %lp1 : i64, !llvm.ptr
      %minns = arith.muli %c60, %giga : i64
      %s = arith.remsi %tn, %minns : i64
      llvm.store %s, %into : i64, !llvm.ptr
      %m = arith.divsi %t, %c60 : i64
      scf.yield %m : i64
    }
    return %r : i64
  }

  // Shows the current minute when it changed, or always with place (a
  // fresh scene: its clock and date commands hold placeholder text at the
  // origin until placed), committing the scene, and arms the timer for
  // the next boundary.
  func.func private @update_clock(%st: !llvm.ptr, %place: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c60 = arith.constant 60 : i64
    %c64 = arith.constant 64 : i64
    %ns = arith.constant 1000000000 : i64
    %clk = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %date = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %lens = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %into = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %tn = llvm.call @desk_time_ns() : () -> i64
    %m = func.call @lock_clock_text(%tn, %clk, %date, %lens, %into) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %old = layout.load %st, @lock_ui::@minute : !llvm.ptr -> i64
    %moved = arith.cmpi ne, %m, %old : i64
    %changed = arith.ori %moved, %place : i1
    scf.if %changed {
      layout.store %m, %st, @lock_ui::@minute : i64, !llvm.ptr
      %s = layout.load %st, @lock_ui::@scene : !llvm.ptr -> !llvm.ptr
      %w = layout.load %st, @lock_ui::@w : !llvm.ptr -> i64
      %h = layout.load %st, @lock_ui::@h : !llvm.ptr -> i64
      %pm = layout.constant @LOCK_CLOCK_PM
      %k1000 = arith.constant 1000 : i64
      %y0 = arith.muli %h, %pm : i64
      %y = arith.divsi %y0, %k1000 : i64
      %pxd = layout.constant @TH_PX_DISPLAY
      %lhd = layout.constant @TH_LH_DISPLAY
      %pxt = layout.constant @TH_PX_TITLE
      %sp = layout.constant @TH_SP_SM
      %px1 = func.call @sc(%st, %pxd) : (!llvm.ptr, i64) -> i64
      %lh1 = func.call @sc(%st, %lhd) : (!llvm.ptr, i64) -> i64
      %px2 = func.call @sc(%st, %pxt) : (!llvm.ptr, i64) -> i64
      %gap = func.call @sc(%st, %sp) : (!llvm.ptr, i64) -> i64
      %mono = layout.constant @FACE_MONO
      %semi = layout.constant @FACE_SANS_SEMIBOLD
      %idc = layout.load %st, @lock_ui::@id_clock : !llvm.ptr -> i64
      %idd = layout.load %st, @lock_ui::@id_date : !llvm.ptr -> i64
      %n1 = llvm.load %lens : !llvm.ptr -> i64
      %lp1 = llvm.getelementptr %lens[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %n2 = llvm.load %lp1 : !llvm.ptr -> i64
      %e1 = func.call @centre(%s, %idc, %clk, %n1, %mono, %px1, %w, %y) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %yd0 = arith.addi %y, %lh1 : i64
      %yd = arith.addi %yd0, %gap : i64
      %e2 = func.call @centre(%s, %idd, %date, %n2, %semi, %px2, %w, %yd) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %sf = layout.load %st, @lock_ui::@surf : !llvm.ptr -> !llvm.ptr
      %e3 = llvm.call @surf_commit_scene(%sf) : (!llvm.ptr) -> i64
    }
    // A frozen clock (desktop.time=) never changes: no timer.
    %fz = llvm.call @desk_time_frozen() : () -> i1
    %tick = arith.cmpi sge, %m, %c0 : i64
    %t1 = arith.constant true
    %nfz = arith.xori %fz, %t1 : i1
    %has = arith.andi %tick, %nfz : i1
    scf.if %has {
      %s0 = llvm.load %into : !llvm.ptr -> i64
      %minns = arith.muli %c60, %ns : i64
      %dns = arith.subi %minns, %s0 : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %dl = arith.addi %now, %dns : i64
      // A rebuild (display, scheme) re-arms a still pending timer.
      %tm = layout.addr %st, @lock_ui::@timer : !llvm.ptr
      %was = llvm.call @timer_cancel(%tm) : (!llvm.ptr) -> i1
      %a = llvm.call @timer_add(%tm, %dl) : (!llvm.ptr, i64) -> i1
    }
    return
  }

  // The hint line for the state (committing the scene).
  func.func private @update_hint(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %hint = layout.load %st, @lock_ui::@hint : !llvm.ptr -> i64
    %hasp = layout.load %st, @lock_ui::@hasp : !llvm.ptr -> i64
    %hc = layout.constant @LOCK_H_CHECKING
    %hw = layout.constant @LOCK_H_WRONG
    %he = layout.constant @LOCK_H_ERROR
    %sp = llvm.mlir.addressof @s_press : !llvm.ptr
    %se = llvm.mlir.addressof @s_enter : !llvm.ptr
    %sc_ = llvm.mlir.addressof @s_checking : !llvm.ptr
    %sw = llvm.mlir.addressof @s_wrong : !llvm.ptr
    %ser = llvm.mlir.addressof @s_error : !llvm.ptr
    %lp = arith.constant 22 : i64
    %le = arith.constant 14 : i64
    %lc = arith.constant 11 : i64
    %lw = arith.constant 14 : i64
    %ler = arith.constant 13 : i64
    %has = arith.cmpi ne, %hasp, %c0 : i64
    %s0 = arith.select %has, %se, %sp : !llvm.ptr
    %l0 = arith.select %has, %le, %lp : i64
    %isc = arith.cmpi eq, %hint, %hc : i64
    %isw = arith.cmpi eq, %hint, %hw : i64
    %ise = arith.cmpi eq, %hint, %he : i64
    %s1 = arith.select %isc, %sc_, %s0 : !llvm.ptr
    %l1 = arith.select %isc, %lc, %l0 : i64
    %s2 = arith.select %isw, %sw, %s1 : !llvm.ptr
    %l2 = arith.select %isw, %lw, %l1 : i64
    %s3 = arith.select %ise, %ser, %s2 : !llvm.ptr
    %l3 = arith.select %ise, %ler, %l2 : i64
    %bad = arith.ori %isw, %ise : i1
    %crit = layout.constant @TH_CRITICAL
    %ink2 = layout.constant @TH_INK2
    %role = arith.select %bad, %crit, %ink2 : i64
    %col = llvm.call @theme_color(%role) : (i64) -> i64
    %s = layout.load %st, @lock_ui::@scene : !llvm.ptr -> !llvm.ptr
    %id = layout.load %st, @lock_ui::@id_hint : !llvm.ptr -> i64
    %w = layout.load %st, @lock_ui::@w : !llvm.ptr -> i64
    %fy = layout.load %st, @lock_ui::@fy : !llvm.ptr -> i64
    %fh = layout.load %st, @lock_ui::@fh : !llvm.ptr -> i64
    %spx = layout.constant @TH_SP_SM
    %gap = func.call @sc(%st, %spx) : (!llvm.ptr, i64) -> i64
    %y0 = arith.addi %fy, %fh : i64
    %y = arith.addi %y0, %gap : i64
    %face = layout.constant @FACE_SANS
    %pxc = layout.constant @TH_PX_CAPTION
    %px = func.call @sc(%st, %pxc) : (!llvm.ptr, i64) -> i64
    %e = func.call @centre(%s, %id, %s3, %l3, %face, %px, %w, %y) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %e2 = llvm.call @scene_set_color(%s, %id, %col) : (!llvm.ptr, i64, i64) -> i64
    %sf = layout.load %st, @lock_ui::@surf : !llvm.ptr -> !llvm.ptr
    %e3 = llvm.call @surf_commit_scene(%sf) : (!llvm.ptr) -> i64
    return
  }

  // Code points of the entered password (UTF-8 lead bytes).
  func.func private @entered(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c192 = arith.constant 192 : i8
    %c128 = arith.constant 128 : i8
    %lk = layout.addr %st, @lock_ui::@llock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %n = layout.load %st, @lock_ui::@pwlen : !llvm.ptr -> i64
    %pw = layout.addr %st, @lock_ui::@pw : !llvm.ptr
    %cp = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %pw[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %p : !llvm.ptr -> i8
      %top = arith.andi %b, %c192 : i8
      %cont = arith.cmpi eq, %top, %c128 : i8
      %k1 = arith.addi %k, %c1 : i64
      %kn = arith.select %cont, %k, %k1 : i64
      scf.yield %kn : i64
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return %cp : i64
  }

  // Dots for the entered code points (at most LOCK_DOTS_MAX), the caret
  // after them; dimmed while checking (committing the field).
  func.func private @update_field(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c2 = arith.constant 2 : i64
    %cp = func.call @entered(%st) : (!llvm.ptr) -> i64
    %max = layout.constant @LOCK_DOTS_MAX
    %nd = arith.minsi %cp, %max : i64
    %cap = arith.muli %max, %c3 : i64
    %buf = llvm.alloca %cap x i8 : (i64) -> !llvm.ptr
    %dot = llvm.mlir.addressof @s_dot : !llvm.ptr
    scf.for %i = %c0 to %nd step %c1 : i64 {
      %o = arith.muli %i, %c3 : i64
      %d = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x = llvm.call @memcpy(%d, %dot, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %len = arith.muli %nd, %c3 : i64
    %fs = layout.load %st, @lock_ui::@fscene : !llvm.ptr -> !llvm.ptr
    %idd = layout.load %st, @lock_ui::@id_dots : !llvm.ptr -> i64
    %idc = layout.load %st, @lock_ui::@id_caret : !llvm.ptr -> i64
    %e0 = llvm.call @scene_set_text(%fs, %idd, %buf, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %face = layout.constant @FACE_SANS
    %pxb = layout.constant @TH_PX_BODY
    %lhb = layout.constant @TH_LH_BODY
    %px = func.call @sc(%st, %pxb) : (!llvm.ptr, i64) -> i64
    %lh = func.call @sc(%st, %lhb) : (!llvm.ptr, i64) -> i64
    %tw = func.call @text_w(%face, %px, %buf, %len) : (i64, i64, !llvm.ptr, i64) -> i64
    %pad = layout.constant @TH_SP_MD
    %x0 = func.call @sc(%st, %pad) : (!llvm.ptr, i64) -> i64
    %fh = layout.load %st, @lock_ui::@fh : !llvm.ptr -> i64
    %dy = arith.subi %fh, %lh : i64
    %y = arith.divsi %dy, %c2 : i64
    %cx = arith.addi %x0, %tw : i64
    %bw = layout.constant @TH_BORDER
    %cw = func.call @sc(%st, %bw) : (!llvm.ptr, i64) -> i64
    %e1 = llvm.call @scene_set_rect(%fs, %idc, %cx, %y, %cw, %lh) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %hint = layout.load %st, @lock_ui::@hint : !llvm.ptr -> i64
    %hc = layout.constant @LOCK_H_CHECKING
    %checking = arith.cmpi eq, %hint, %hc : i64
    %ink3 = layout.constant @TH_INK3
    %ink1 = layout.constant @TH_INK1
    %role = arith.select %checking, %ink3, %ink1 : i64
    %col = llvm.call @theme_color(%role) : (i64) -> i64
    %e2 = llvm.call @scene_set_color(%fs, %idd, %col) : (!llvm.ptr, i64, i64) -> i64
    %fsf = layout.load %st, @lock_ui::@fsurf : !llvm.ptr -> !llvm.ptr
    %e3 = llvm.call @surf_commit_scene(%fsf) : (!llvm.ptr) -> i64
    return
  }

  // Builds both scenes and surfaces at the display's size and shows the
  // layers.  0 | -ENOMEM | compositor error.
  // Builds both scenes at the display's size, commits them and stores them
  // with their surfaces (not shown: place); 0 or -errno (nothing kept).
  func.func private @build(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %k1000 = arith.constant 1000 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %d = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %de = llvm.call @desk_display(%d) : (!llvm.ptr) -> i64
    %w = llvm.load %d : !llvm.ptr -> i64
    %hp = llvm.getelementptr %d[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %spp = llvm.getelementptr %d[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %h = llvm.load %hp : !llvm.ptr -> i64
    %scale = llvm.load %spp : !llvm.ptr -> i64
    layout.store %w, %st, @lock_ui::@w : i64, !llvm.ptr
    layout.store %h, %st, @lock_ui::@h : i64, !llvm.ptr
    layout.store %scale, %st, @lock_ui::@scale : i64, !llvm.ptr
    %fwl = layout.constant @TH_NOTIF_W
    %fhl = layout.constant @TH_LAUNCHER_ROW
    %fw = func.call @sc(%st, %fwl) : (!llvm.ptr, i64) -> i64
    %fh = func.call @sc(%st, %fhl) : (!llvm.ptr, i64) -> i64
    %dw = arith.subi %w, %fw : i64
    %fx = arith.divsi %dw, %c2 : i64
    %fpm = layout.constant @LOCK_FIELD_PM
    %fy0 = arith.muli %h, %fpm : i64
    %fy = arith.divsi %fy0, %k1000 : i64
    layout.store %fx, %st, @lock_ui::@fx : i64, !llvm.ptr
    layout.store %fy, %st, @lock_ui::@fy : i64, !llvm.ptr
    layout.store %fw, %st, @lock_ui::@fw : i64, !llvm.ptr
    layout.store %fh, %st, @lock_ui::@fh : i64, !llvm.ptr
    %cap = layout.constant @LOCK_SCENE_CAP
    %s = llvm.call @scene_new(%w, %h, %cap, %c0) : (i64, i64, i64, i64) -> !llvm.ptr
    %fs = llvm.call @scene_new(%fw, %fh, %cap, %c0) : (i64, i64, i64, i64) -> !llvm.ptr
    %ns = llvm.icmp "eq" %s, %z : !llvm.ptr
    %nfs = llvm.icmp "eq" %fs, %z : !llvm.ptr
    %nn = arith.ori %ns, %nfs : i1
    cf.cond_br %nn, ^nomem(%s, %fs : !llvm.ptr, !llvm.ptr), ^texts
  ^nomem(%a: !llvm.ptr, %b: !llvm.ptr):
    %ha = llvm.icmp "ne" %a, %z : !llvm.ptr
    %hb = llvm.icmp "ne" %b, %z : !llvm.ptr
    scf.if %ha {
      llvm.call @scene_free(%a) : (!llvm.ptr) -> ()
    }
    scf.if %hb {
      llvm.call @scene_free(%b) : (!llvm.ptr) -> ()
    }
    return %enomem : i64
  ^texts:
    // Clock (Display, Mono figures), date (Title), hint (Caption): placed
    // and filled by update_clock / update_hint.
    %dot = llvm.mlir.addressof @s_dot : !llvm.ptr
    %ink1r = layout.constant @TH_INK1
    %ink2r = layout.constant @TH_INK2
    %ink1 = llvm.call @theme_color(%ink1r) : (i64) -> i64
    %ink2 = llvm.call @theme_color(%ink2r) : (i64) -> i64
    %mono = layout.constant @FACE_MONO
    %semi = layout.constant @FACE_SANS_SEMIBOLD
    %sans = layout.constant @FACE_SANS
    %pxd = layout.constant @TH_PX_DISPLAY
    %lhd = layout.constant @TH_LH_DISPLAY
    %pxt = layout.constant @TH_PX_TITLE
    %lht = layout.constant @TH_LH_TITLE
    %pxc = layout.constant @TH_PX_CAPTION
    %lhc = layout.constant @TH_LH_CAPTION
    %pxb = layout.constant @TH_PX_BODY
    %lhb = layout.constant @TH_LH_BODY
    %a1 = func.call @sc(%st, %pxd) : (!llvm.ptr, i64) -> i64
    %a2 = func.call @sc(%st, %lhd) : (!llvm.ptr, i64) -> i64
    %a3 = func.call @sc(%st, %pxt) : (!llvm.ptr, i64) -> i64
    %a4 = func.call @sc(%st, %lht) : (!llvm.ptr, i64) -> i64
    %a5 = func.call @sc(%st, %pxc) : (!llvm.ptr, i64) -> i64
    %a6 = func.call @sc(%st, %lhc) : (!llvm.ptr, i64) -> i64
    %a7 = func.call @sc(%st, %pxb) : (!llvm.ptr, i64) -> i64
    %a8 = func.call @sc(%st, %lhb) : (!llvm.ptr, i64) -> i64
    %idc = llvm.call @scene_add_text(%s, %c0, %c0, %dot, %c3, %mono, %a1, %a2, %c0, %ink1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %idd = llvm.call @scene_add_text(%s, %c0, %c0, %dot, %c3, %semi, %a3, %a4, %c0, %ink1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %idh = llvm.call @scene_add_text(%s, %c0, %c0, %dot, %c3, %sans, %a5, %a6, %c0, %ink2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    // Field: the control fill with TH_R_CONTROL corners, the dots, the
    // caret (System Blue: where the keyboard goes).
    %rr = layout.constant @TH_R_CONTROL
    %rad = func.call @sc(%st, %rr) : (!llvm.ptr, i64) -> i64
    %ctlr = layout.constant @TH_CONTROL
    %ctl = llvm.call @theme_color(%ctlr) : (i64) -> i64
    %accr = layout.constant @TH_ACCENT
    %acc = llvm.call @theme_color(%accr) : (i64) -> i64
    %idf = llvm.call @scene_add_round_rect(%fs, %c0, %c0, %fw, %fh, %rad, %ctl) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %pad = layout.constant @TH_SP_MD
    %px0 = func.call @sc(%st, %pad) : (!llvm.ptr, i64) -> i64
    %dy = arith.subi %fh, %a8 : i64
    %ty = arith.divsi %dy, %c2 : i64
    %idt = llvm.call @scene_add_text(%fs, %px0, %ty, %dot, %c3, %sans, %a7, %a8, %c0, %ink1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %bw = layout.constant @TH_BORDER
    %cw = func.call @sc(%st, %bw) : (!llvm.ptr, i64) -> i64
    %idk = llvm.call @scene_add_rect(%fs, %px0, %ty, %cw, %a8, %acc) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %m0 = arith.minsi %idc, %idd : i64
    %m1 = arith.minsi %m0, %idh : i64
    %m2 = arith.minsi %m1, %idf : i64
    %m3 = arith.minsi %m2, %idt : i64
    %m4 = arith.minsi %m3, %idk : i64
    %bad = arith.cmpi slt, %m4, %c0 : i64
    cf.cond_br %bad, ^fail(%m4 : i64), ^surfs
  ^surfs:
    layout.store %idc, %st, @lock_ui::@id_clock : i64, !llvm.ptr
    layout.store %idd, %st, @lock_ui::@id_date : i64, !llvm.ptr
    layout.store %idh, %st, @lock_ui::@id_hint : i64, !llvm.ptr
    layout.store %idt, %st, @lock_ui::@id_dots : i64, !llvm.ptr
    layout.store %idk, %st, @lock_ui::@id_caret : i64, !llvm.ptr
    %sf = llvm.call @surf_new_scene(%s, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %fsf = llvm.call @surf_new_scene(%fs, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %n1 = llvm.icmp "eq" %sf, %z : !llvm.ptr
    %n2 = llvm.icmp "eq" %fsf, %z : !llvm.ptr
    %n12 = arith.ori %n1, %n2 : i1
    cf.cond_br %n12, ^nosurf(%sf, %fsf : !llvm.ptr, !llvm.ptr), ^show
  ^nosurf(%x: !llvm.ptr, %y: !llvm.ptr):
    %hx = llvm.icmp "ne" %x, %z : !llvm.ptr
    %hy = llvm.icmp "ne" %y, %z : !llvm.ptr
    scf.if %hx {
      llvm.call @surf_release(%x) : (!llvm.ptr) -> ()
    }
    scf.if %hy {
      llvm.call @surf_release(%y) : (!llvm.ptr) -> ()
    }
    cf.br ^fail(%enomem : i64)
  ^show:
    layout.store %s, %st, @lock_ui::@scene : !llvm.ptr, !llvm.ptr
    layout.store %fs, %st, @lock_ui::@fscene : !llvm.ptr, !llvm.ptr
    layout.store %sf, %st, @lock_ui::@surf : !llvm.ptr, !llvm.ptr
    layout.store %fsf, %st, @lock_ui::@fsurf : !llvm.ptr, !llvm.ptr
    %place = arith.constant true
    func.call @update_clock(%st, %place) : (!llvm.ptr, i1) -> ()
    func.call @update_hint(%st) : (!llvm.ptr) -> ()
    func.call @update_field(%st) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^fail(%fe: i64):
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%fs) : (!llvm.ptr) -> ()
    return %fe : i64
  }

  // Shows (or, shown, updates at once) both layers at the built size.
  func.func private @place(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c255 = arith.constant 255 : i64
    %w = layout.load %st, @lock_ui::@w : !llvm.ptr -> i64
    %h = layout.load %st, @lock_ui::@h : !llvm.ptr -> i64
    %fx = layout.load %st, @lock_ui::@fx : !llvm.ptr -> i64
    %fy = layout.load %st, @lock_ui::@fy : !llvm.ptr -> i64
    %fw = layout.load %st, @lock_ui::@fw : !llvm.ptr -> i64
    %fh = layout.load %st, @lock_ui::@fh : !llvm.ptr -> i64
    %sf = layout.load %st, @lock_ui::@surf : !llvm.ptr -> !llvm.ptr
    %fsf = layout.load %st, @lock_ui::@fsurf : !llvm.ptr -> !llvm.ptr
    %ssz = layout.size @comp_style
    %sty = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %fsty = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %frost = layout.constant @MATERIAL_FROST
    %mnone = layout.constant @MATERIAL_NONE
    %snone = layout.constant @SHADOW_NONE
    layout.store %c0, %sty, @comp_style::@radius : i64, !llvm.ptr
    layout.store %frost, %sty, @comp_style::@material : i64, !llvm.ptr
    layout.store %snone, %sty, @comp_style::@shadow : i64, !llvm.ptr
    layout.store %c0, %sty, @comp_style::@border_w : i64, !llvm.ptr
    layout.store %c0, %sty, @comp_style::@border_color : i64, !llvm.ptr
    // The frost layer covers the display at every size by itself
    // (COMP_STYLE_FILL: placed by the compositor at a rebuild, before the
    // first frame at the new size).
    %sflags1 = layout.constant @COMP_STYLE_FILL
    layout.store %sflags1, %sty, @comp_style::@flags : i64, !llvm.ptr
    layout.store %c0, %fsty, @comp_style::@radius : i64, !llvm.ptr
    layout.store %mnone, %fsty, @comp_style::@material : i64, !llvm.ptr
    layout.store %snone, %fsty, @comp_style::@shadow : i64, !llvm.ptr
    layout.store %c0, %fsty, @comp_style::@border_w : i64, !llvm.ptr
    layout.store %c0, %fsty, @comp_style::@border_color : i64, !llvm.ptr
    %sflags2 = arith.constant 0 : i64
    layout.store %sflags2, %fsty, @comp_style::@flags : i64, !llvm.ptr
    %z0 = layout.constant @DESK_Z_LOCK
    %z1 = arith.addi %z0, %c1 : i64
    %e1 = llvm.call @compositor_layer_show(%sf, %c0, %c0, %w, %h, %z0, %c255, %sty) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %e2 = llvm.call @compositor_layer_show(%fsf, %fx, %fy, %fw, %fh, %z1, %c255, %fsty) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %e = arith.minsi %e1, %e2 : i64
    return %e : i64
  }

  // Releases the surfaces and scenes (hidden already).
  func.func private @drop(%st: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %sf = layout.load %st, @lock_ui::@surf : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %sf, %z : !llvm.ptr
    scf.if %has {
      %fsf = layout.load %st, @lock_ui::@fsurf : !llvm.ptr -> !llvm.ptr
      %s = layout.load %st, @lock_ui::@scene : !llvm.ptr -> !llvm.ptr
      %fs = layout.load %st, @lock_ui::@fscene : !llvm.ptr -> !llvm.ptr
      llvm.call @surf_release(%sf) : (!llvm.ptr) -> ()
      llvm.call @surf_release(%fsf) : (!llvm.ptr) -> ()
      llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
      llvm.call @scene_free(%fs) : (!llvm.ptr) -> ()
      layout.store %z, %st, @lock_ui::@surf : !llvm.ptr, !llvm.ptr
      layout.store %z, %st, @lock_ui::@fsurf : !llvm.ptr, !llvm.ptr
      layout.store %z, %st, @lock_ui::@scene : !llvm.ptr, !llvm.ptr
      layout.store %z, %st, @lock_ui::@fscene : !llvm.ptr, !llvm.ptr
    }
    %c0 = arith.constant 0 : i64
    layout.store %c0, %st, @lock_ui::@shake : i64, !llvm.ptr
    return
  }

  // Clears the entered password (wiped).
  func.func private @clear_pw(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %max = layout.constant @LOCK_PW_MAX
    %lk = layout.addr %st, @lock_ui::@llock : !llvm.ptr
    %pw = layout.addr %st, @lock_ui::@pw : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    llvm.call @ct_wipe(%pw, %max) : (!llvm.ptr, i64) -> ()
    layout.store %c0, %st, @lock_ui::@pwlen : i64, !llvm.ptr
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return
  }

  // Animation completions (the compositor's loop task): the lock task
  // does the work, so every layer edit happens in one task.  A fade-out
  // that ended (landed or superseded): drop the surfaces once both
  // layers are gone.
  func.func private @on_hidden(%ctx: !llvm.ptr, %sf: !llvm.ptr, %done: i64) {
    %g = layout.constant @LOCK_P_GONE
    func.call @poke(%ctx, %g) : (!llvm.ptr, i64) -> ()
    return
  }

  // A shake step that landed asks for the next; a superseded one (a new
  // shake, a rebuild, the unlock fade) ends the shake.
  func.func private @on_shake(%ctx: !llvm.ptr, %sf: !llvm.ptr, %done: i64) {
    %c0 = arith.constant 0 : i64
    %landed = arith.cmpi ne, %done, %c0 : i64
    scf.if %landed {
      %b = layout.constant @LOCK_P_SHAKE
      func.call @poke(%ctx, %b) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Issues the wrong-password shake's next step (lock task): the field
  // layer to +d, -d, ... and back to its place, LOCK_SHAKE_STEPS steps of
  // TH_MS_MICRO / 2 (@shake: steps issued; 0 after the last one landed
  // or when the layer refused the animation).
  func.func private @shake_step(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c255 = arith.constant 255 : i64
    %k = layout.load %st, @lock_ui::@shake : !llvm.ptr -> i64
    %steps = layout.constant @LOCK_SHAKE_STEPS
    %more = arith.cmpi slt, %k, %steps : i64
    scf.if %more {
      %spd = layout.constant @TH_SP_SM
      %d = func.call @sc(%st, %spd) : (!llvm.ptr, i64) -> i64
      %nd = arith.subi %c0, %d : i64
      %odd = arith.andi %k, %c1 : i64
      %isodd = arith.cmpi ne, %odd, %c0 : i64
      %off0 = arith.select %isodd, %nd, %d : i64
      %lastk = arith.subi %steps, %c1 : i64
      %islast = arith.cmpi eq, %k, %lastk : i64
      %off = arith.select %islast, %c0, %off0 : i64
      %fx = layout.load %st, @lock_ui::@fx : !llvm.ptr -> i64
      %fy = layout.load %st, @lock_ui::@fy : !llvm.ptr -> i64
      %fw = layout.load %st, @lock_ui::@fw : !llvm.ptr -> i64
      %fh = layout.load %st, @lock_ui::@fh : !llvm.ptr -> i64
      %x = arith.addi %fx, %off : i64
      %micro = layout.constant @TH_MS_MICRO
      %ms = arith.divsi %micro, %c2 : i64
      %curve = layout.constant @CURVE_EASE_IN_OUT_CUBIC
      %k1 = arith.addi %k, %c1 : i64
      %fsf = layout.load %st, @lock_ui::@fsurf : !llvm.ptr -> !llvm.ptr
      %fn = work.fn_addr @on_shake
      %e = llvm.call @compositor_layer_animate(%fsf, %x, %fy, %fw, %fh, %c255, %ms, %curve, %c0, %fn, %st) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %next = arith.select %ok, %k1, %c0 : i64
      layout.store %next, %st, @lock_ui::@shake : i64, !llvm.ptr
    } else {
      layout.store %c0, %st, @lock_ui::@shake : i64, !llvm.ptr
    }
    return
  }

  // Unlocks: input back to the desktop, both layers fade out over
  // TH_MS_WINDOW_CLOSE and hide.
  func.func private @unlock(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    func.call @clear_pw(%st) : (!llvm.ptr) -> ()
    layout.store %c0, %st, @lock_ui::@shown : i64, !llvm.ptr
    layout.store %c0, %st, @lock_ui::@shake : i64, !llvm.ptr
    %tm = layout.addr %st, @lock_ui::@timer : !llvm.ptr
    %tc = llvm.call @timer_cancel(%tm) : (!llvm.ptr) -> i1
    %u = llvm.call @desk_unlock(%st) : (!llvm.ptr) -> i64
    %w = layout.load %st, @lock_ui::@w : !llvm.ptr -> i64
    %h = layout.load %st, @lock_ui::@h : !llvm.ptr -> i64
    %fx = layout.load %st, @lock_ui::@fx : !llvm.ptr -> i64
    %fy = layout.load %st, @lock_ui::@fy : !llvm.ptr -> i64
    %fw = layout.load %st, @lock_ui::@fw : !llvm.ptr -> i64
    %fh = layout.load %st, @lock_ui::@fh : !llvm.ptr -> i64
    %ms = layout.constant @TH_MS_WINDOW_CLOSE
    %curve = layout.constant @CURVE_EASE_OUT_QUINT
    %hide = layout.constant @COMP_ANIM_HIDE
    %fn = work.fn_addr @on_hidden
    %sf = layout.load %st, @lock_ui::@surf : !llvm.ptr -> !llvm.ptr
    %fsf = layout.load %st, @lock_ui::@fsurf : !llvm.ptr -> !llvm.ptr
    %e1 = llvm.call @compositor_layer_animate(%sf, %c0, %c0, %w, %h, %c0, %ms, %curve, %hide, %fn, %st) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %e2 = llvm.call @compositor_layer_animate(%fsf, %fx, %fy, %fw, %fh, %c0, %ms, %curve, %hide, %fn, %st) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    // A fade the compositor refused: the greeter goes at once.
    %e = arith.minsi %e1, %e2 : i64
    %bad = arith.cmpi slt, %e, %c0 : i64
    scf.if %bad {
      %h1 = llvm.call @compositor_layer_hide(%sf) : (!llvm.ptr) -> i64
      %h2 = llvm.call @compositor_layer_hide(%fsf) : (!llvm.ptr) -> i64
      %g = layout.constant @LOCK_P_GONE
      func.call @poke(%st, %g) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Return: the entered password checked in this task (one Argon2id at
  // the record's parameters whatever was typed, then a constant-time
  // compare: the only timing is the KDF's).
  func.func private @check(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %hc = layout.constant @LOCK_H_CHECKING
    layout.store %hc, %st, @lock_ui::@hint atomic release : i64, !llvm.ptr
    func.call @update_hint(%st) : (!llvm.ptr) -> ()
    func.call @update_field(%st) : (!llvm.ptr) -> ()
    %max = layout.constant @LOCK_PW_MAX
    %buf = llvm.alloca %max x i8 : (i64) -> !llvm.ptr
    %lk = layout.addr %st, @lock_ui::@llock : !llvm.ptr
    %pw = layout.addr %st, @lock_ui::@pw : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %n = layout.load %st, @lock_ui::@pwlen : !llvm.ptr -> i64
    %cp = llvm.call @memcpy(%buf, %pw, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    %r = func.call @lock_check_password(%buf, %n) : (!llvm.ptr, i64) -> i64
    llvm.call @ct_wipe(%buf, %max) : (!llvm.ptr, i64) -> ()
    %ok = arith.cmpi eq, %r, %c1 : i64
    %none = arith.cmpi eq, %r, %enoent : i64
    %open = arith.ori %ok, %none : i1
    %wrong = arith.cmpi eq, %r, %c0 : i64
    scf.if %open {
      func.call @unlock(%st) : (!llvm.ptr) -> ()
    } else {
      %hw = layout.constant @LOCK_H_WRONG
      %he = layout.constant @LOCK_H_ERROR
      %h = arith.select %wrong, %hw, %he : i64
      layout.store %h, %st, @lock_ui::@hint atomic release : i64, !llvm.ptr
      func.call @clear_pw(%st) : (!llvm.ptr) -> ()
      func.call @update_hint(%st) : (!llvm.ptr) -> ()
      func.call @update_field(%st) : (!llvm.ptr) -> ()
      layout.store %c0, %st, @lock_ui::@shake : i64, !llvm.ptr
      func.call @shake_step(%st) : (!llvm.ptr) -> ()
    }
    return
  }

  // A greeter failure: printed, and the build retried a second later (the
  // minute timer's poke; the desktop stays locked meanwhile).
  func.func private @failed(%st: !llvm.ptr, %e: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m = llvm.mlir.addressof @m_lockfail : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %pos = arith.subi %c0, %e : i64
    llvm.call @putu64(%pos) : (i64) -> ()
    %nl = llvm.mlir.addressof @m_lnl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    layout.store %c1, %st, @lock_ui::@retry : i64, !llvm.ptr
    %ns = layout.constant @LOCK_RETRY_NS
    %now = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %now, %ns : i64
    %tm = layout.addr %st, @lock_ui::@timer : !llvm.ptr
    %was = llvm.call @timer_cancel(%tm) : (!llvm.ptr) -> i1
    %a = llvm.call @timer_add(%tm, %dl) : (!llvm.ptr, i64) -> i1
    return
  }

  // Builds and shows the greeter where none is shown; on a failure nothing
  // is kept and the build is retried.
  func.func private @present(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    layout.store %c0, %st, @lock_ui::@retry : i64, !llvm.ptr
    %e0 = func.call @build(%st) : (!llvm.ptr) -> i64
    %ok = arith.cmpi eq, %e0, %c0 : i64
    %e = scf.if %ok -> (i64) {
      %p = func.call @place(%st) : (!llvm.ptr) -> i64
      scf.yield %p : i64
    } else {
      scf.yield %e0 : i64
    }
    %bad = arith.cmpi slt, %e, %c0 : i64
    scf.if %bad {
      func.call @hide_layers(%st) : (!llvm.ptr) -> ()
      func.call @drop(%st) : (!llvm.ptr) -> ()
      func.call @failed(%st, %e) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // A display or scheme change while shown: the new layers are built
  // first and swapped in (compositor_layer_swap, then placed), so no
  // frame lacks the greeter.  When the build fails the old layer is
  // stretched over the whole display (scaled: it still covers it) and the
  // build is retried.
  func.func private @restyle(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c255 = arith.constant 255 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %osf = layout.load %st, @lock_ui::@surf : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %osf, %z : !llvm.ptr
    cf.cond_br %none, ^fresh, ^swap
  ^fresh:
    func.call @present(%st) : (!llvm.ptr) -> ()
    return
  ^swap:
    layout.store %c0, %st, @lock_ui::@retry : i64, !llvm.ptr
    %ofsf = layout.load %st, @lock_ui::@fsurf : !llvm.ptr -> !llvm.ptr
    %os = layout.load %st, @lock_ui::@scene : !llvm.ptr -> !llvm.ptr
    %ofs = layout.load %st, @lock_ui::@fscene : !llvm.ptr -> !llvm.ptr
    %ofx = layout.load %st, @lock_ui::@fx : !llvm.ptr -> i64
    %ofy = layout.load %st, @lock_ui::@fy : !llvm.ptr -> i64
    %ofw = layout.load %st, @lock_ui::@fw : !llvm.ptr -> i64
    %ofh = layout.load %st, @lock_ui::@fh : !llvm.ptr -> i64
    %e = func.call @build(%st) : (!llvm.ptr) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    cf.cond_br %ok, ^built, ^keep(%e : i64)
  ^built:
    %sf = layout.load %st, @lock_ui::@surf : !llvm.ptr -> !llvm.ptr
    %fsf = layout.load %st, @lock_ui::@fsurf : !llvm.ptr -> !llvm.ptr
    %s1 = llvm.call @compositor_layer_swap(%osf, %sf) : (!llvm.ptr, !llvm.ptr) -> i64
    %s2 = llvm.call @compositor_layer_swap(%ofsf, %fsf) : (!llvm.ptr, !llvm.ptr) -> i64
    %pl = func.call @place(%st) : (!llvm.ptr) -> i64
    llvm.call @surf_release(%osf) : (!llvm.ptr) -> ()
    llvm.call @surf_release(%ofsf) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%os) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%ofs) : (!llvm.ptr) -> ()
    %e12 = arith.minsi %s1, %s2 : i64
    %ep = arith.minsi %e12, %pl : i64
    %bad = arith.cmpi slt, %ep, %c0 : i64
    scf.if %bad {
      func.call @failed(%st, %ep) : (!llvm.ptr, i64) -> ()
    }
    return
  ^keep(%ke: i64):
    // build kept nothing: the old greeter stays, over the whole display.
    layout.store %osf, %st, @lock_ui::@surf : !llvm.ptr, !llvm.ptr
    layout.store %ofsf, %st, @lock_ui::@fsurf : !llvm.ptr, !llvm.ptr
    layout.store %os, %st, @lock_ui::@scene : !llvm.ptr, !llvm.ptr
    layout.store %ofs, %st, @lock_ui::@fscene : !llvm.ptr, !llvm.ptr
    layout.store %ofx, %st, @lock_ui::@fx : i64, !llvm.ptr
    layout.store %ofy, %st, @lock_ui::@fy : i64, !llvm.ptr
    layout.store %ofw, %st, @lock_ui::@fw : i64, !llvm.ptr
    layout.store %ofh, %st, @lock_ui::@fh : i64, !llvm.ptr
    %d = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %de = llvm.call @desk_display(%d) : (!llvm.ptr) -> i64
    %w = llvm.load %d : !llvm.ptr -> i64
    %hp = llvm.getelementptr %d[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %h = llvm.load %hp : !llvm.ptr -> i64
    layout.store %w, %st, @lock_ui::@w : i64, !llvm.ptr
    layout.store %h, %st, @lock_ui::@h : i64, !llvm.ptr
    %lin = layout.constant @CURVE_LINEAR
    %ae = llvm.call @compositor_layer_animate(%osf, %c0, %c0, %w, %h, %c255, %c0, %lin, %c0, %z, %z) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    func.call @failed(%st, %ke) : (!llvm.ptr, i64) -> ()
    return
  }

  // Shows the greeter (lock task).  The desktop is locked and grabbed
  // first, whatever the build does: a failed build never leaves the
  // desktop open (it is retried while locked).
  func.func private @show(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c160 = arith.constant 160 : i64
    %buf = llvm.alloca %c160 x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @settings_password(%buf, %c160) : (!llvm.ptr, i64) -> i64
    llvm.call @ct_wipe(%buf, %c160) : (!llvm.ptr, i64) -> ()
    // A record the store cannot read now counts as a password: the
    // greeter asks for one and every check fails until it reads again.
    %has = arith.cmpi ne, %n, %c0 : i64
    %hasp = arith.extui %has : i1 to i64
    layout.store %hasp, %st, @lock_ui::@hasp : i64, !llvm.ptr
    %he = layout.constant @LOCK_H_ENTER
    layout.store %he, %st, @lock_ui::@hint atomic release : i64, !llvm.ptr
    func.call @clear_pw(%st) : (!llvm.ptr) -> ()
    // The last unlock's fade may still run: its layers go at once.
    func.call @hide_layers(%st) : (!llvm.ptr) -> ()
    func.call @drop(%st) : (!llvm.ptr) -> ()
    // Locked and grabbed in one step (any other grab is taken away and
    // none can come between).
    layout.store %c1, %st, @lock_ui::@shown : i64, !llvm.ptr
    %cl = layout.addr %st, @lock_ui::@client : !llvm.ptr
    %r = llvm.call @desk_lock(%cl, %st) : (!llvm.ptr, !llvm.ptr) -> i64
    %lf = arith.cmpi slt, %r, %c0 : i64
    scf.if %lf {
      func.call @failed(%st, %r) : (!llvm.ptr, i64) -> ()
    }
    func.call @present(%st) : (!llvm.ptr) -> ()
    return
  }

  // Hides both layers while their surfaces exist (no-op otherwise).
  func.func private @hide_layers(%st: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %sf = layout.load %st, @lock_ui::@surf : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %sf, %z : !llvm.ptr
    scf.if %has {
      %fsf = layout.load %st, @lock_ui::@fsurf : !llvm.ptr -> !llvm.ptr
      %h1 = llvm.call @compositor_layer_hide(%sf) : (!llvm.ptr) -> i64
      %h2 = llvm.call @compositor_layer_hide(%fsf) : (!llvm.ptr) -> i64
    }
    return
  }

  // 1 when both layers are no longer shown (faded out and hidden).
  func.func private @layers_gone(%st: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %out = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %sf = layout.load %st, @lock_ui::@surf : !llvm.ptr -> !llvm.ptr
    %fsf = layout.load %st, @lock_ui::@fsurf : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %sf, %z : !llvm.ptr
    %r = scf.if %has -> (i1) {
      %a = llvm.call @compositor_layer_state(%sf, %out) : (!llvm.ptr, !llvm.ptr) -> i64
      %b = llvm.call @compositor_layer_state(%fsf, %out) : (!llvm.ptr, !llvm.ptr) -> i64
      %ga = arith.cmpi slt, %a, %c0 : i64
      %gb = arith.cmpi slt, %b, %c0 : i64
      %g = arith.andi %ga, %gb : i1
      scf.yield %g : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // The lock task: sleeps until poked, then does the pending work.
  func.func private @lock_main(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %wk = layout.addr %st, @lock_ui::@wake : !llvm.ptr
    %pp = layout.addr %st, @lock_ui::@pending : !llvm.ptr
    %bshow = layout.constant @LOCK_P_SHOW
    %bedit = layout.constant @LOCK_P_EDIT
    %bcheck = layout.constant @LOCK_P_CHECK
    %bclock = layout.constant @LOCK_P_CLOCK
    %brest = layout.constant @LOCK_P_RESTYLE
    %bshake = layout.constant @LOCK_P_SHAKE
    %bgone = layout.constant @LOCK_P_GONE
    scf.while : () -> () {
      scf.condition(%true)
    } do {
      llvm.call @wait_reset(%wk) : (!llvm.ptr) -> ()
      %idp = layout.addr %st, @lock_ui::@idle : !llvm.ptr
      llvm.store %c0, %idp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %p = llvm.atomicrmw xchg %pp, %c0 acq_rel : !llvm.ptr, i64
      %none = arith.cmpi eq, %p, %c0 : i64
      scf.if %none {
        // Idle: lock_state's LOCK_ST_SETTLED may read 1 until a poke.
        %c1i = arith.constant 1 : i64
        llvm.store %c1i, %idp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %v = work.wait %wk
      } else {
        %shown0 = layout.load %st, @lock_ui::@shown : !llvm.ptr -> i64
        %up0 = arith.cmpi ne, %shown0, %c0 : i64
        %g0 = arith.andi %p, %bgone : i64
        %gone = arith.cmpi ne, %g0, %c0 : i64
        %notup = arith.cmpi eq, %shown0, %c0 : i64
        %dropit = arith.andi %gone, %notup : i1
        scf.if %dropit {
          %both = func.call @layers_gone(%st) : (!llvm.ptr) -> i1
          scf.if %both {
            func.call @drop(%st) : (!llvm.ptr) -> ()
          }
        }
        %s0 = arith.andi %p, %bshow : i64
        %wantshow = arith.cmpi ne, %s0, %c0 : i64
        %doshow = arith.andi %wantshow, %notup : i1
        scf.if %doshow {
          func.call @show(%st) : (!llvm.ptr) -> ()
        }
        // lock_start waits for the first show (the boot greeter is in the
        // desktop's first reported frame).
        %rdy = layout.addr %st, @lock_ui::@ready : !llvm.ptr
        work.wake %rdy, %c0
        %shown = layout.load %st, @lock_ui::@shown : !llvm.ptr -> i64
        %up = arith.cmpi ne, %shown, %c0 : i64
        scf.if %up {
          %r0 = arith.andi %p, %brest : i64
          %rest = arith.cmpi ne, %r0, %c0 : i64
          // A pending retry (a failed build) runs on the timer's poke.
          %k0 = arith.andi %p, %bclock : i64
          %clk = arith.cmpi ne, %k0, %c0 : i64
          %rt = layout.load %st, @lock_ui::@retry : !llvm.ptr -> i64
          %retry = arith.cmpi ne, %rt, %c0 : i64
          %rclk = arith.andi %clk, %retry : i1
          %again = arith.ori %rest, %rclk : i1
          scf.if %again {
            func.call @restyle(%st) : (!llvm.ptr) -> ()
          }
          // The rest edits the greeter's scenes: only while they exist.
          %zp = llvm.mlir.zero : !llvm.ptr
          %sfn = layout.load %st, @lock_ui::@surf : !llvm.ptr -> !llvm.ptr
          %built = llvm.icmp "ne" %sfn, %zp : !llvm.ptr
          %tick = arith.xori %retry, %true : i1
          %clk1 = arith.andi %clk, %tick : i1
          %doclk = arith.andi %clk1, %built : i1
          scf.if %doclk {
            %keep = arith.constant false
            func.call @update_clock(%st, %keep) : (!llvm.ptr, i1) -> ()
          }
          %sh0 = arith.andi %p, %bshake : i64
          %shk = arith.cmpi ne, %sh0, %c0 : i64
          %running = layout.load %st, @lock_ui::@shake : !llvm.ptr -> i64
          %inshake = arith.cmpi sgt, %running, %c0 : i64
          %step0 = arith.andi %shk, %inshake : i1
          %step = arith.andi %step0, %built : i1
          scf.if %step {
            func.call @shake_step(%st) : (!llvm.ptr) -> ()
          }
          %e0 = arith.andi %p, %bedit : i64
          %edit0 = arith.cmpi ne, %e0, %c0 : i64
          %edit = arith.andi %edit0, %built : i1
          scf.if %edit {
            func.call @update_hint(%st) : (!llvm.ptr) -> ()
            func.call @update_field(%st) : (!llvm.ptr) -> ()
          }
          %c0b = arith.andi %p, %bcheck : i64
          %chk0 = arith.cmpi ne, %c0b, %c0 : i64
          %chk = arith.andi %chk0, %built : i1
          scf.if %chk {
            func.call @check(%st) : (!llvm.ptr) -> ()
          }
        }
      }
      scf.yield
    }
    return %c0 : i64
  }

  //===-- hub callbacks (the hub task: never block) ------------------------===//

  func.func private @cl_size(%ctx: !llvm.ptr, %w: i64, %h: i64, %scale: i64) -> !llvm.ptr {
    %sf = layout.load %ctx, @lock_ui::@surf : !llvm.ptr -> !llvm.ptr
    return %sf : !llvm.ptr
  }

  // Keys of the grab: Return checks, BackSpace deletes a code point,
  // Escape clears; everything is consumed.  Ignored while checking.
  func.func private @cl_key(%ctx: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c192 = arith.constant 192 : i8
    %c128 = arith.constant 128 : i8
    %v32 = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
    %code32 = layout.load %ev, @ui_event::@code : !llvm.ptr -> i32
    %v = arith.extsi %v32 : i32 to i64
    %code = arith.extsi %code32 : i32 to i64
    %down = arith.cmpi ne, %v, %c0 : i64
    %hint = layout.load %ctx, @lock_ui::@hint atomic acquire : !llvm.ptr -> i64
    %hc = layout.constant @LOCK_H_CHECKING
    %idle = arith.cmpi ne, %hint, %hc : i64
    %go = arith.andi %down, %idle : i1
    scf.if %go {
      %kr = layout.load %ctx, @lock_ui::@k_ret : !llvm.ptr -> i64
      %kk = layout.load %ctx, @lock_ui::@k_kpent : !llvm.ptr -> i64
      %kb = layout.load %ctx, @lock_ui::@k_bs : !llvm.ptr -> i64
      %ke = layout.load %ctx, @lock_ui::@k_esc : !llvm.ptr -> i64
      %isr = arith.cmpi eq, %code, %kr : i64
      %isk = arith.cmpi eq, %code, %kk : i64
      %ret = arith.ori %isr, %isk : i1
      %isb = arith.cmpi eq, %code, %kb : i64
      %ise = arith.cmpi eq, %code, %ke : i64
      scf.if %ret {
        %b = layout.constant @LOCK_P_CHECK
        func.call @poke(%ctx, %b) : (!llvm.ptr, i64) -> ()
      }
      %edit = arith.ori %isb, %ise : i1
      scf.if %edit {
        %lk = layout.addr %ctx, @lock_ui::@llock : !llvm.ptr
        %pw = layout.addr %ctx, @lock_ui::@pw : !llvm.ptr
        llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
        %n = layout.load %ctx, @lock_ui::@pwlen : !llvm.ptr -> i64
        // BackSpace: back over continuation bytes to the code point's
        // lead byte; Escape: everything.
        %cut = scf.while (%i = %n) : (i64) -> i64 {
          %pos = arith.cmpi sgt, %i, %c0 : i64
          %more = scf.if %pos -> (i1) {
            %j = arith.subi %i, %c1 : i64
            %p = llvm.getelementptr %pw[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %b = llvm.load %p : !llvm.ptr -> i8
            %top = arith.andi %b, %c192 : i8
            %cont = arith.cmpi eq, %top, %c128 : i8
            scf.yield %cont : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.condition(%more) %i : i64
        } do {
        ^bb0(%i: i64):
          %j = arith.subi %i, %c1 : i64
          scf.yield %j : i64
        }
        %pos = arith.cmpi sgt, %cut, %c0 : i64
        %back = arith.subi %cut, %c1 : i64
        %nb = arith.select %pos, %back, %c0 : i64
        %nn = arith.select %ise, %c0, %nb : i64
        %gone = arith.subi %n, %nn : i64
        %from = llvm.getelementptr %pw[%nn] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @ct_wipe(%from, %gone) : (!llvm.ptr, i64) -> ()
        layout.store %nn, %ctx, @lock_ui::@pwlen : i64, !llvm.ptr
        llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
        %b = layout.constant @LOCK_P_EDIT
        func.call @poke(%ctx, %b) : (!llvm.ptr, i64) -> ()
      }
    }
    return %c1 : i64
  }

  // Typed text (control characters dropped): appended while it fits.
  func.func private @cl_text(%ctx: !llvm.ptr, %s: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i8
    %c127 = arith.constant 127 : i8
    %first = llvm.load %s : !llvm.ptr -> i8
    %ctl0 = arith.cmpi ult, %first, %c32 : i8
    %del = arith.cmpi eq, %first, %c127 : i8
    %ctl = arith.ori %ctl0, %del : i1
    %some = arith.cmpi sgt, %n, %c0 : i64
    %hint = layout.load %ctx, @lock_ui::@hint atomic acquire : !llvm.ptr -> i64
    %hc = layout.constant @LOCK_H_CHECKING
    %idle = arith.cmpi ne, %hint, %hc : i64
    %ok0 = arith.andi %some, %idle : i1
    %true = arith.constant true
    %nctl = arith.xori %ctl, %true : i1
    %ok = arith.andi %ok0, %nctl : i1
    scf.if %ok {
      %max = layout.constant @LOCK_PW_MAX
      %lk = layout.addr %ctx, @lock_ui::@llock : !llvm.ptr
      llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
      %len = layout.load %ctx, @lock_ui::@pwlen : !llvm.ptr -> i64
      %end = arith.addi %len, %n : i64
      %fits = arith.cmpi sle, %end, %max : i64
      scf.if %fits {
        %pw = layout.addr %ctx, @lock_ui::@pw : !llvm.ptr
        %d = llvm.getelementptr %pw[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %cp = llvm.call @memcpy(%d, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        layout.store %end, %ctx, @lock_ui::@pwlen : i64, !llvm.ptr
      }
      llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
      // A wrong-password hint gives way to typing.
      %hw = layout.constant @LOCK_H_WRONG
      %he = layout.constant @LOCK_H_ERROR
      %bad0 = arith.cmpi eq, %hint, %hw : i64
      %bad1 = arith.cmpi eq, %hint, %he : i64
      %bad = arith.ori %bad0, %bad1 : i1
      scf.if %bad {
        %hn = layout.constant @LOCK_H_ENTER
        layout.store %hn, %ctx, @lock_ui::@hint atomic release : i64, !llvm.ptr
      }
      %b = layout.constant @LOCK_P_EDIT
      func.call @poke(%ctx, %b) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func private @cl_scheme(%ctx: !llvm.ptr, %scheme: i64) {
    %r = layout.constant @LOCK_P_RESTYLE
    func.call @poke(%ctx, %r) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @on_desk(%ctx: !llvm.ptr, %bits: i64) {
    %c0 = arith.constant 0 : i64
    %disp = layout.constant @DESK_EV_DISPLAY
    %d = arith.andi %bits, %disp : i64
    %ch = arith.cmpi ne, %d, %c0 : i64
    scf.if %ch {
      %r = layout.constant @LOCK_P_RESTYLE
      func.call @poke(%ctx, %r) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func private @on_super_l(%ctx: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %r = func.call @lock_now() : () -> i64
    return %c1 : i64
  }

  func.func private @on_minute(%arg: !llvm.ptr) {
    %b = layout.constant @LOCK_P_CLOCK
    func.call @poke(%arg, %b) : (!llvm.ptr, i64) -> ()
    return
  }

  // Key code of the NUL-less name s of n bytes.
  func.func private @code_of(%s: !llvm.ptr, %n: i64) -> i64 {
    %c = llvm.call @ui_key_lookup(%s, %n) : (!llvm.ptr, i64) -> i64
    return %c : i64
  }

  func.func @lock_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %st = func.call @ui() : () -> !llvm.ptr
    %t0 = layout.load %st, @lock_ui::@task : !llvm.ptr -> !llvm.ptr
    %started = llvm.icmp "ne" %t0, %z : !llvm.ptr
    cf.cond_br %started, ^out(%ebusy : i64), ^keys
  ^keys:
    %kl = llvm.mlir.addressof @k_l : !llvm.ptr
    %kr = llvm.mlir.addressof @k_return : !llvm.ptr
    %kk = llvm.mlir.addressof @k_kpenter : !llvm.ptr
    %kb = llvm.mlir.addressof @k_bs : !llvm.ptr
    %ke = llvm.mlir.addressof @k_esc : !llvm.ptr
    %cl = func.call @code_of(%kl, %c1) : (!llvm.ptr, i64) -> i64
    %cr = func.call @code_of(%kr, %c6) : (!llvm.ptr, i64) -> i64
    %ck = func.call @code_of(%kk, %c8) : (!llvm.ptr, i64) -> i64
    %cb = func.call @code_of(%kb, %c9) : (!llvm.ptr, i64) -> i64
    %c6e = arith.constant 6 : i64
    %ce = func.call @code_of(%ke, %c6e) : (!llvm.ptr, i64) -> i64
    layout.store %cr, %st, @lock_ui::@k_ret : i64, !llvm.ptr
    layout.store %ck, %st, @lock_ui::@k_kpent : i64, !llvm.ptr
    layout.store %cb, %st, @lock_ui::@k_bs : i64, !llvm.ptr
    layout.store %ce, %st, @lock_ui::@k_esc : i64, !llvm.ptr
    %cli = layout.addr %st, @lock_ui::@client : !llvm.ptr
    %fsz = work.fn_addr @cl_size
    %fkey = work.fn_addr @cl_key
    %ftxt = work.fn_addr @cl_text
    %fsch = work.fn_addr @cl_scheme
    layout.store %fsz, %cli, @desk_client::@size : !llvm.ptr, !llvm.ptr
    layout.store %fkey, %cli, @desk_client::@key : !llvm.ptr, !llvm.ptr
    layout.store %ftxt, %cli, @desk_client::@text : !llvm.ptr, !llvm.ptr
    layout.store %fsch, %cli, @desk_client::@scheme : !llvm.ptr, !llvm.ptr
    %tm = layout.addr %st, @lock_ui::@timer : !llvm.ptr
    %fmin = work.fn_addr @on_minute
    llvm.call @timer_init(%tm, %fmin, %st) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %meta = layout.constant @UI_MOD_META
    %fsl = work.fn_addr @on_super_l
    %b = llvm.call @desk_bind(%meta, %cl, %fsl, %st) : (i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %bok = arith.cmpi eq, %b, %c0 : i64
    cf.cond_br %bok, ^listen, ^out(%b : i64)
  ^listen:
    %fd = work.fn_addr @on_desk
    %l = llvm.call @desk_listen(%fd, %st) : (!llvm.ptr, !llvm.ptr) -> i64
    %lok = arith.cmpi eq, %l, %c0 : i64
    cf.cond_br %lok, ^action, ^out(%l : i64)
  ^action:
    %aid = llvm.mlir.addressof @a_id : !llvm.ptr
    %alabel = llvm.mlir.addressof @a_label : !llvm.ptr
    %asyn = llvm.mlir.addressof @a_syn : !llvm.ptr
    %afn = work.fn_addr @lock_action
    %a = llvm.call @launcher_action_add(%aid, %alabel, %asyn, %afn, %st) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %aok = arith.cmpi eq, %a, %c0 : i64
    cf.cond_br %aok, ^spawn, ^out(%a : i64)
  ^spawn:
    %t = work.spawn @lock_main(%st) interactive
    %not = llvm.icmp "eq" %t, %z : !llvm.ptr
    cf.cond_br %not, ^out(%enomem : i64), ^first
  ^first:
    layout.store %t, %st, @lock_ui::@task : !llvm.ptr, !llvm.ptr
    %r = func.call @lock_now() : () -> i64
    // The greeter is up (or its failure printed) before the caller goes
    // on: desktop_ready's report then holds it.
    %rdy = layout.addr %st, @lock_ui::@ready : !llvm.ptr
    %v = work.wait %rdy
    cf.br ^out(%r : i64)
  ^out(%e: i64):
    return %e : i64
  }

  // The launcher's "Lock Screen" action (launcher_action_add): fn(ctx).
  func.func private @lock_action(%ctx: !llvm.ptr) -> i64 {
    %r = func.call @lock_now() : () -> i64
    return %r : i64
  }

  func.func @lock_now() -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %st = func.call @ui() : () -> !llvm.ptr
    %t = layout.load %st, @lock_ui::@task : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      %b = layout.constant @LOCK_P_SHOW
      func.call @poke(%st, %b) : (!llvm.ptr, i64) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @lock_state(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %enodev = arith.constant -19 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %st = func.call @ui() : () -> !llvm.ptr
    %t = layout.load %st, @lock_ui::@task : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      %shown = layout.load %st, @lock_ui::@shown : !llvm.ptr -> i64
      %hint = layout.load %st, @lock_ui::@hint atomic acquire : !llvm.ptr -> i64
      %n = func.call @entered(%st) : (!llvm.ptr) -> i64
      %tm = layout.addr %st, @lock_ui::@timer : !llvm.ptr
      %slot = layout.load %tm, @timer::@slot atomic acquire : !llvm.ptr -> i64
      %armed = arith.cmpi ne, %slot, %cm1 : i64
      %clk = arith.extui %armed : i1 to i64
      %sf = layout.load %st, @lock_ui::@surf : !llvm.ptr -> !llvm.ptr
      %held = llvm.icmp "ne" %sf, %z : !llvm.ptr
      %lay = arith.extui %held : i1 to i64
      %i0 = layout.constant @LOCK_ST_SHOWN
      %i1 = layout.constant @LOCK_ST_HINT
      %i2 = layout.constant @LOCK_ST_ENTERED
      %i3 = layout.constant @LOCK_ST_CLOCK
      %i4 = layout.constant @LOCK_ST_LAYERS
      %i5 = layout.constant @LOCK_ST_SETTLED
      %idle = layout.load %st, @lock_ui::@idle atomic acquire : !llvm.ptr -> i64
      %pend = layout.load %st, @lock_ui::@pending atomic acquire : !llvm.ptr -> i64
      %shk = layout.load %st, @lock_ui::@shake : !llvm.ptr -> i64
      %s_a = arith.cmpi ne, %idle, %c0 : i64
      %s_b = arith.cmpi eq, %pend, %c0 : i64
      %s_c = arith.cmpi eq, %shk, %c0 : i64
      %s_d = arith.cmpi ne, %shown, %c0 : i64
      %s_ab = arith.andi %s_a, %s_b : i1
      %s_cd = arith.andi %s_c, %s_d : i1
      %s_abcd = arith.andi %s_ab, %s_cd : i1
      %s_all = arith.andi %s_abcd, %held : i1
      %settled = arith.extui %s_all : i1 to i64
      %p5 = llvm.getelementptr %out[%i5] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %settled, %p5 : i64, !llvm.ptr
      %p0 = llvm.getelementptr %out[%i0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p1 = llvm.getelementptr %out[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p2 = llvm.getelementptr %out[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p3 = llvm.getelementptr %out[%i3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p4 = llvm.getelementptr %out[%i4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %shown, %p0 : i64, !llvm.ptr
      llvm.store %hint, %p1 : i64, !llvm.ptr
      llvm.store %n, %p2 : i64, !llvm.ptr
      llvm.store %clk, %p3 : i64, !llvm.ptr
      llvm.store %lay, %p4 : i64, !llvm.ptr
      scf.yield %c0 : i64
    }
    return %r : i64
  }
}
