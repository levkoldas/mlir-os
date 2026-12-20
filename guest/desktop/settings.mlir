// Desktop settings: typed values kept durably in the system object
// "desktop.settings" (net/sysobj.mlir sysobj_get / sysobj_put: one record
// in shard 0 of the default store, replaced atomically and committed on
// every change), with change listeners for the components.
//
// Keys and values (guest/layout/settings.mlir):
//   SET_SCHEME          SCHEME_DARK (default) | SCHEME_LIGHT
//   SET_WALLPAPER       store object id of the user wallpaper, 0 (default):
//                       the procedural one (desktop/wallpaper.mlir)
//   SET_MOTION          MOTION_FULL (default) | MOTION_REDUCED
//   SET_DOCK_AUTOHIDE   1 (default) | 0
//   SET_TZ              POSIX TZ string (lib/time/tz.mlir grammar), at
//                       most SETTINGS_TZ_MAX bytes; unset: the boot
//                       argument tz=, else UTC
//   SET_PASSWORD        the lock password's PHC string (desktop/lock.mlir),
//                       at most SETTINGS_PHC_MAX bytes; unset: none
// The record (@settings_rec, 256 bytes) carries SETTINGS_VERSION; a
// record of another size or version, or with a value out of range, reads
// as -EINVAL and the defaults apply until the next change replaces it.
// A store error reading the record (it exists but cannot be read now:
// I/O, memory) is not a default: the integer keys and the zone read as
// the defaults meanwhile, but settings_password returns the error (the
// lock screen fails closed) and every change fails with it (a record not
// read is never overwritten), and the next call reads again.
// The record is the whole state, so one put commits a change of any key
// atomically (a crash leaves the old or the new record: sysobj).
//
// API:
//   settings_load() -> 0 | -EINVAL (stored record invalid) | -EAGAIN (no
//       store mounted) | store error: reads the record (absent: the
//       defaults, 0); on an error the defaults are in effect (a store
//       error: until a later call reads the record)
//   settings_start() -> settings_load's result: loads, then applies the
//       scheme (theme_set_scheme) and reduced motion
//       (compositor_reduced_motion); kmain, before compositor_boot, so
//       the first frame is in the stored scheme
//   settings_get(key) -> value | -EINVAL (not an integer key)
//   settings_set(key, value) -> 0 | -EINVAL (key or value out of range) |
//       -EAGAIN (no store) | store error (also the error that keeps the
//       stored record unread): stores the new record, then
//       applies it (scheme, motion) and calls the listeners; an unchanged
//       value stores nothing and calls nobody.  On an error nothing changed
//   settings_tz(out) -> 0 | -EINVAL: the time zone in effect into out
//       (@tz): the stored string, else the boot argument tz= (tz_boot)
//   settings_tz_string(buf, cap) -> n (0: unset) | -EMSGSIZE
//   settings_set_tz(str, len) -> 0 | -EINVAL (len > SETTINGS_TZ_MAX or
//       not a POSIX TZ string) | settings_set's errors; len 0 unsets
//   settings_password(buf, cap) -> n (0: none) | -EMSGSIZE | the store
//       error that keeps the stored record unread
//   settings_set_password(phc, len) -> 0 | -EINVAL (len > SETTINGS_PHC_MAX)
//       | settings_set's errors; len 0 removes the password
//   settings_listen(fn, ctx) -> 0 | -ENOSPC (SETTINGS_LISTENERS): fn(ctx,
//       key) after each change, in the changing task, in registration
//       order, outside every lock (a listener may read settings; it must
//       not block for long: wake its own task for real work)
// Before the first load every call loads first (lazily).
//
// Concurrency: one scheduler-aware mutex (sync/mutex.mlir) serialises
// loads, reads of the record and changes (a change holds it across its
// put: one shard-0 commit); a second one serialises applying the scheme
// and motion, each applying the value current then; listeners register under a spinlock and are
// published by a release store of the count.  A put that finds another
// sysobj writer busy (-EAGAIN while a store is mounted) is retried every
// SETTINGS_RETRY_NS, at most SETTINGS_RETRIES times (sysobj: "callers
// retry").  Costs: get O(1); a change O(record) plus one sysobj_put (O(log
// n) tree work and a commit) plus O(listeners); settings_tz O(len).
// State: @settings (guest/layout/settings.mlir), one static instance.
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @mutex_lock(!llvm.ptr)
  llvm.func @mutex_unlock(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @sysobj_get(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @sysobj_put(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @theme_set_scheme(i64) -> i64
  llvm.func @compositor_reduced_motion(i64)
  llvm.func @tz_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @tz_boot(!llvm.ptr) -> i64

  llvm.mlir.global internal @settings_state(dense<0> : tensor<696xi8>) {alignment = 64 : i64} : !llvm.array<696 x i8>
  llvm.mlir.global internal constant @settings_name("desktop.settings") {alignment = 1 : i64}

  func.func private @state() -> !llvm.ptr {
    %s = llvm.mlir.addressof @settings_state : !llvm.ptr
    return %s : !llvm.ptr
  }

  // The defaults into record r.
  func.func private @defaults(%r: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z8 = arith.constant 0 : i8
    %sz = layout.size @settings_rec
    %m = llvm.call @memset(%r, %z8, %sz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %ver = layout.constant @SETTINGS_VERSION
    %dark = layout.constant @SCHEME_DARK
    %full = layout.constant @MOTION_FULL
    layout.store %ver, %r, @settings_rec::@version : i64, !llvm.ptr
    layout.store %dark, %r, @settings_rec::@scheme : i64, !llvm.ptr
    layout.store %c0, %r, @settings_rec::@wallpaper : i64, !llvm.ptr
    layout.store %full, %r, @settings_rec::@motion : i64, !llvm.ptr
    layout.store %c1, %r, @settings_rec::@dock_autohide : i64, !llvm.ptr
    return
  }

  // 0 <= v <= hi.
  func.func private @in(%v: i64, %hi: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %a = arith.cmpi sge, %v, %c0 : i64
    %b = arith.cmpi sle, %v, %hi : i64
    %r = arith.andi %a, %b : i1
    return %r : i1
  }

  // Whether value v is valid for integer key k (k < SET_INT_KEYS).
  func.func private @value_ok(%k: i64, %v: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %max = arith.constant 9223372036854775807 : i64
    %kw = layout.constant @SET_WALLPAPER
    %isw = arith.cmpi eq, %k, %kw : i64
    // Scheme, motion and dock autohide are 0 / 1 (SCHEME_LIGHT 0,
    // SCHEME_DARK 1; MOTION_FULL 0, MOTION_REDUCED 1).
    %hi = arith.select %isw, %max, %c1 : i64
    %r = func.call @in(%v, %hi) : (i64, i64) -> i1
    return %r : i1
  }

  // The integer field of key k of record r.
  func.func private @field(%r: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %ks = layout.constant @SET_SCHEME
    %kw = layout.constant @SET_WALLPAPER
    %km = layout.constant @SET_MOTION
    %ps = layout.addr %r, @settings_rec::@scheme : !llvm.ptr
    %pw = layout.addr %r, @settings_rec::@wallpaper : !llvm.ptr
    %pm = layout.addr %r, @settings_rec::@motion : !llvm.ptr
    %pd = layout.addr %r, @settings_rec::@dock_autohide : !llvm.ptr
    %is = arith.cmpi eq, %k, %ks : i64
    %iw = arith.cmpi eq, %k, %kw : i64
    %im = arith.cmpi eq, %k, %km : i64
    %a = arith.select %im, %pm, %pd : !llvm.ptr
    %b = arith.select %iw, %pw, %a : !llvm.ptr
    %c = arith.select %is, %ps, %b : !llvm.ptr
    return %c : !llvm.ptr
  }

  // Whether stored record r is valid.
  func.func private @rec_ok(%r: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nk = layout.constant @SET_INT_KEYS
    %want = layout.constant @SETTINGS_VERSION
    %ver = layout.load %r, @settings_rec::@version : !llvm.ptr -> i64
    %vok = arith.cmpi eq, %ver, %want : i64
    %fok = scf.for %k = %c0 to %nk step %c1 iter_args(%ok = %vok) -> (i1) : i64 {
      %p = func.call @field(%r, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %p : !llvm.ptr -> i64
      %g = func.call @value_ok(%k, %v) : (i64, i64) -> i1
      %ok2 = arith.andi %ok, %g : i1
      scf.yield %ok2 : i1
    }
    %tzmax = layout.constant @SETTINGS_TZ_MAX
    %phcmax = layout.constant @SETTINGS_PHC_MAX
    %tl = layout.load %r, @settings_rec::@tz_len : !llvm.ptr -> i64
    %pl = layout.load %r, @settings_rec::@phc_len : !llvm.ptr -> i64
    %tok = func.call @in(%tl, %tzmax) : (i64, i64) -> i1
    %pok = func.call @in(%pl, %phcmax) : (i64, i64) -> i1
    %a = arith.andi %fok, %tok : i1
    %b = arith.andi %a, %pok : i1
    return %b : i1
  }

  // Under the mutex: the stored record into the state (the defaults when
  // absent, invalid or unreadable; the error is returned).  Absent (no
  // object, or no store at all), valid and invalid records settle the
  // state (@loaded 1); a store error (the record exists but could not be
  // read) leaves @loaded 0 and @err set, so the next call reads again and
  // nothing is decided on values the store may still hold.
  func.func private @load_locked(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %eagain = arith.constant -11 : i64
    %einval = arith.constant -22 : i64
    %emsgsize = arith.constant -90 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @settings_rec
    %buf = llvm.alloca %sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %name = llvm.mlir.addressof @settings_name : !llvm.ptr
    %nl = layout.constant @SETTINGS_NAME_LEN
    %n = llvm.call @sysobj_get(%name, %nl, %buf, %sz) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %rec = layout.addr %s, @settings::@rec : !llvm.ptr
    %got = arith.cmpi sge, %n, %c0 : i64
    %r = scf.if %got -> (i64) {
      %whole = arith.cmpi eq, %n, %sz : i64
      %ok = scf.if %whole -> (i1) {
        %v = func.call @rec_ok(%buf) : (!llvm.ptr) -> i1
        scf.yield %v : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.if %ok {
        %cp = llvm.call @memcpy(%rec, %buf, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      } else {
        func.call @defaults(%rec) : (!llvm.ptr) -> ()
      }
      %e = arith.select %ok, %c0, %einval : i64
      scf.yield %e : i64
    } else {
      func.call @defaults(%rec) : (!llvm.ptr) -> ()
      %absent = arith.cmpi eq, %n, %enoent : i64
      // A record larger than ours is of another format: invalid.
      %big = arith.cmpi eq, %n, %emsgsize : i64
      %e0 = arith.select %big, %einval, %n : i64
      %e = arith.select %absent, %c0, %e0 : i64
      scf.yield %e : i64
    }
    // Settled unless the store failed to read a record it may hold.
    %nostore0 = arith.cmpi eq, %n, %eagain : i64
    %nostore = scf.if %nostore0 -> (i1) {
      %st = llvm.call @store_default() : () -> !llvm.ptr
      %none = llvm.icmp "eq" %st, %z : !llvm.ptr
      scf.yield %none : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %read = arith.cmpi sge, %n, %c0 : i64
    %absent2 = arith.cmpi eq, %n, %enoent : i64
    %big2 = arith.cmpi eq, %n, %emsgsize : i64
    %s0 = arith.ori %read, %absent2 : i1
    %s1 = arith.ori %s0, %big2 : i1
    %settled = arith.ori %s1, %nostore : i1
    %err = arith.select %settled, %c0, %r : i64
    layout.store %err, %s, @settings::@err : i64, !llvm.ptr
    scf.if %settled {
      layout.store %c1, %s, @settings::@loaded atomic release : i64, !llvm.ptr
    }
    return %r : i64
  }

  // Locks the mutex, loading first while no load settled the record:
  // 0, or the store error that kept the stored record unread (the
  // defaults are in effect meanwhile).
  func.func private @enter(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %mu = layout.addr %s, @settings::@mu : !llvm.ptr
    llvm.call @mutex_lock(%mu) : (!llvm.ptr) -> ()
    %l = layout.load %s, @settings::@loaded atomic acquire : !llvm.ptr -> i64
    %no = arith.cmpi eq, %l, %c0 : i64
    scf.if %no {
      %e = func.call @load_locked(%s) : (!llvm.ptr) -> i64
    }
    %err = layout.load %s, @settings::@err : !llvm.ptr -> i64
    return %err : i64
  }

  func.func private @leave(%s: !llvm.ptr) {
    %mu = layout.addr %s, @settings::@mu : !llvm.ptr
    llvm.call @mutex_unlock(%mu) : (!llvm.ptr) -> ()
    return
  }

  // Under the mutex: stores record r (retrying while another sysobj
  // writer is busy) and makes it current.  0 | error.
  func.func private @put_locked(%s: !llvm.ptr, %r: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eagain = arith.constant -11 : i64
    %tries = layout.constant @SETTINGS_RETRIES
    %ns = layout.constant @SETTINGS_RETRY_NS
    %z = llvm.mlir.zero : !llvm.ptr
    %name = llvm.mlir.addressof @settings_name : !llvm.ptr
    %nl = layout.constant @SETTINGS_NAME_LEN
    %sz = layout.size @settings_rec
    %res:2 = scf.while (%i = %c0) : (i64) -> (i64, i64) {
      %e = llvm.call @sysobj_put(%name, %nl, %r, %sz) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %busy0 = arith.cmpi eq, %e, %eagain : i64
      %more = arith.cmpi slt, %i, %tries : i64
      %b1 = arith.andi %busy0, %more : i1
      // -EAGAIN also means no store at all: that is final.
      %again = scf.if %b1 -> (i1) {
        %st = llvm.call @store_default() : () -> !llvm.ptr
        %has = llvm.icmp "ne" %st, %z : !llvm.ptr
        scf.yield %has : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%again) %i, %e : i64, i64
    } do {
    ^bb0(%i: i64, %e: i64):
      %s1 = llvm.call @sleep_ns(%ns) : (i64) -> i1
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    %ok = arith.cmpi eq, %res#1, %c0 : i64
    scf.if %ok {
      %rec = layout.addr %s, @settings::@rec : !llvm.ptr
      %cp = llvm.call @memcpy(%rec, %r, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return %res#1 : i64
  }

  // Applies key k's current value (scheme, motion) and calls the
  // listeners.  No lock held.  The value applied is read again under
  // @amu, not the one this change stored: of two concurrent changes the
  // last to apply applies the last stored, so the display never stays
  // on a value the record no longer holds.
  func.func private @changed(%s: !llvm.ptr, %k: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ks = layout.constant @SET_SCHEME
    %km = layout.constant @SET_MOTION
    %is = arith.cmpi eq, %k, %ks : i64
    %im = arith.cmpi eq, %k, %km : i64
    %ap = arith.ori %is, %im : i1
    scf.if %ap {
      %amu = layout.addr %s, @settings::@amu : !llvm.ptr
      llvm.call @mutex_lock(%amu) : (!llvm.ptr) -> ()
      %v = func.call @settings_get(%k) : (i64) -> i64
      scf.if %is {
        %t = llvm.call @theme_set_scheme(%v) : (i64) -> i64
      }
      scf.if %im {
        llvm.call @compositor_reduced_motion(%v) : (i64) -> ()
      }
      llvm.call @mutex_unlock(%amu) : (!llvm.ptr) -> ()
    }
    %n = layout.load %s, @settings::@nlisten atomic acquire : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %f = layout.load %s, @settings::@fn[%i] : !llvm.ptr -> !llvm.ptr
      %x = layout.load %s, @settings::@ctx[%i] : !llvm.ptr -> !llvm.ptr
      llvm.call %f(%x, %k) : !llvm.ptr, (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @settings_load() -> i64 {
    %s = func.call @state() : () -> !llvm.ptr
    %mu = layout.addr %s, @settings::@mu : !llvm.ptr
    llvm.call @mutex_lock(%mu) : (!llvm.ptr) -> ()
    %r = func.call @load_locked(%s) : (!llvm.ptr) -> i64
    llvm.call @mutex_unlock(%mu) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @settings_start() -> i64 {
    %r = func.call @settings_load() : () -> i64
    %ks = layout.constant @SET_SCHEME
    %km = layout.constant @SET_MOTION
    %scheme = func.call @settings_get(%ks) : (i64) -> i64
    %motion = func.call @settings_get(%km) : (i64) -> i64
    %t = llvm.call @theme_set_scheme(%scheme) : (i64) -> i64
    llvm.call @compositor_reduced_motion(%motion) : (i64) -> ()
    return %r : i64
  }

  func.func @settings_get(%k: i64) -> i64 {
    %einval = arith.constant -22 : i64
    %nk = layout.constant @SET_INT_KEYS
    %c1 = arith.constant 1 : i64
    %hi = arith.subi %nk, %c1 : i64
    %ok = func.call @in(%k, %hi) : (i64, i64) -> i1
    %r = scf.if %ok -> (i64) {
      %s = func.call @state() : () -> !llvm.ptr
      %le = func.call @enter(%s) : (!llvm.ptr) -> i64
      %rec = layout.addr %s, @settings::@rec : !llvm.ptr
      %p = func.call @field(%rec, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %p : !llvm.ptr -> i64
      func.call @leave(%s) : (!llvm.ptr) -> ()
      scf.yield %v : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @settings_set(%k: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %nk = layout.constant @SET_INT_KEYS
    %hi = arith.subi %nk, %c1 : i64
    %kok = func.call @in(%k, %hi) : (i64, i64) -> i1
    %vok = scf.if %kok -> (i1) {
      %g = func.call @value_ok(%k, %v) : (i64, i64) -> i1
      scf.yield %g : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    cf.cond_br %vok, ^set, ^out(%einval : i64)
  ^set:
    %s = func.call @state() : () -> !llvm.ptr
    %le = func.call @enter(%s) : (!llvm.ptr) -> i64
    // A record the store could not read is never overwritten.
    %unread = arith.cmpi ne, %le, %c0 : i64
    cf.cond_br %unread, ^failed, ^cmp
  ^failed:
    func.call @leave(%s) : (!llvm.ptr) -> ()
    cf.br ^out(%le : i64)
  ^cmp:
    %rec = layout.addr %s, @settings::@rec : !llvm.ptr
    %p = func.call @field(%rec, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %old = llvm.load %p : !llvm.ptr -> i64
    %same = arith.cmpi eq, %old, %v : i64
    cf.cond_br %same, ^unchanged, ^put
  ^unchanged:
    func.call @leave(%s) : (!llvm.ptr) -> ()
    cf.br ^out(%c0 : i64)
  ^put:
    %sz = layout.size @settings_rec
    %nr = llvm.alloca %sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cp = llvm.call @memcpy(%nr, %rec, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %np = func.call @field(%nr, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %v, %np : i64, !llvm.ptr
    %e = func.call @put_locked(%s, %nr) : (!llvm.ptr, !llvm.ptr) -> i64
    func.call @leave(%s) : (!llvm.ptr) -> ()
    %ok = arith.cmpi eq, %e, %c0 : i64
    scf.if %ok {
      func.call @changed(%s, %k) : (!llvm.ptr, i64) -> ()
    }
    cf.br ^out(%e : i64)
  ^out(%r: i64):
    return %r : i64
  }

  // String value of key k (SET_TZ or SET_PASSWORD) into buf.  The
  // password of a record the store could not read is that error (never
  // "none": the lock screen fails closed); the zone is the default's.
  func.func private @get_str(%k: i64, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %emsgsize = arith.constant -90 : i64
    %kt = layout.constant @SET_TZ
    %ist = arith.cmpi eq, %k, %kt : i64
    %s = func.call @state() : () -> !llvm.ptr
    %le = func.call @enter(%s) : (!llvm.ptr) -> i64
    %rec = layout.addr %s, @settings::@rec : !llvm.ptr
    %tl = layout.load %rec, @settings_rec::@tz_len : !llvm.ptr -> i64
    %pl = layout.load %rec, @settings_rec::@phc_len : !llvm.ptr -> i64
    %tp = layout.addr %rec, @settings_rec::@tz : !llvm.ptr
    %pp = layout.addr %rec, @settings_rec::@phc : !llvm.ptr
    %n = arith.select %ist, %tl, %pl : i64
    %src = arith.select %ist, %tp, %pp : !llvm.ptr
    %fits = arith.cmpi sle, %n, %cap : i64
    scf.if %fits {
      %cp = llvm.call @memcpy(%buf, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    func.call @leave(%s) : (!llvm.ptr) -> ()
    %r0 = arith.select %fits, %n, %emsgsize : i64
    %unread = arith.cmpi ne, %le, %c0 : i64
    %ispw = arith.xori %ist, %true : i1
    %fail = arith.andi %unread, %ispw : i1
    %r = arith.select %fail, %le, %r0 : i64
    return %r : i64
  }

  // Stores string value str[0, len) of key k (SET_TZ or SET_PASSWORD;
  // len checked by the caller).
  func.func private @set_str(%k: i64, %str: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %z8 = arith.constant 0 : i8
    %kt = layout.constant @SET_TZ
    %ist = arith.cmpi eq, %k, %kt : i64
    %s = func.call @state() : () -> !llvm.ptr
    %le = func.call @enter(%s) : (!llvm.ptr) -> i64
    // A record the store could not read is never overwritten.
    %unread = arith.cmpi ne, %le, %c0 : i64
    cf.cond_br %unread, ^failed, ^put
  ^failed:
    func.call @leave(%s) : (!llvm.ptr) -> ()
    return %le : i64
  ^put:
    %rec = layout.addr %s, @settings::@rec : !llvm.ptr
    %sz = layout.size @settings_rec
    %nr = llvm.alloca %sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cp = llvm.call @memcpy(%nr, %rec, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %tp = layout.addr %nr, @settings_rec::@tz : !llvm.ptr
    %pp = layout.addr %nr, @settings_rec::@phc : !llvm.ptr
    %tmax = layout.constant @SETTINGS_TZ_MAX
    %pmax = layout.constant @SETTINGS_PHC_MAX
    %dst = arith.select %ist, %tp, %pp : !llvm.ptr
    %max = arith.select %ist, %tmax, %pmax : i64
    %m = llvm.call @memset(%dst, %z8, %max) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %c2 = llvm.call @memcpy(%dst, %str, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    scf.if %ist {
      layout.store %len, %nr, @settings_rec::@tz_len : i64, !llvm.ptr
    } else {
      layout.store %len, %nr, @settings_rec::@phc_len : i64, !llvm.ptr
    }
    %e = func.call @put_locked(%s, %nr) : (!llvm.ptr, !llvm.ptr) -> i64
    func.call @leave(%s) : (!llvm.ptr) -> ()
    %ok = arith.cmpi eq, %e, %c0 : i64
    scf.if %ok {
      func.call @changed(%s, %k) : (!llvm.ptr, i64) -> ()
    }
    return %e : i64
  }

  func.func @settings_tz(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %kt = layout.constant @SET_TZ
    %max = layout.constant @SETTINGS_TZ_MAX
    %buf = llvm.alloca %max x i8 : (i64) -> !llvm.ptr
    %n = func.call @get_str(%kt, %buf, %max) : (i64, !llvm.ptr, i64) -> i64
    %set = arith.cmpi sgt, %n, %c0 : i64
    %r = scf.if %set -> (i64) {
      %e = llvm.call @tz_parse(%buf, %n, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %e : i64
    } else {
      %e = llvm.call @tz_boot(%out) : (!llvm.ptr) -> i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  func.func @settings_tz_string(%buf: !llvm.ptr, %cap: i64) -> i64 {
    %kt = layout.constant @SET_TZ
    %r = func.call @get_str(%kt, %buf, %cap) : (i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @settings_set_tz(%str: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %kt = layout.constant @SET_TZ
    %max = layout.constant @SETTINGS_TZ_MAX
    %lok = func.call @in(%len, %max) : (i64, i64) -> i1
    cf.cond_br %lok, ^check, ^out(%einval : i64)
  ^check:
    %some = arith.cmpi sgt, %len, %c0 : i64
    %pe = scf.if %some -> (i64) {
      %tsz = layout.size @tz
      %tz = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %e = llvm.call @tz_parse(%str, %len, %tz) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %c0 : i64
    }
    %valid = arith.cmpi eq, %pe, %c0 : i64
    cf.cond_br %valid, ^set, ^out(%einval : i64)
  ^set:
    %r = func.call @set_str(%kt, %str, %len) : (i64, !llvm.ptr, i64) -> i64
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @settings_password(%buf: !llvm.ptr, %cap: i64) -> i64 {
    %kp = layout.constant @SET_PASSWORD
    %r = func.call @get_str(%kp, %buf, %cap) : (i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @settings_set_password(%phc: !llvm.ptr, %len: i64) -> i64 {
    %einval = arith.constant -22 : i64
    %kp = layout.constant @SET_PASSWORD
    %max = layout.constant @SETTINGS_PHC_MAX
    %lok = func.call @in(%len, %max) : (i64, i64) -> i1
    %r = scf.if %lok -> (i64) {
      %e = func.call @set_str(%kp, %phc, %len) : (i64, !llvm.ptr, i64) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @settings_listen(%fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enospc = arith.constant -28 : i64
    %max = layout.constant @SETTINGS_LISTENERS
    %s = func.call @state() : () -> !llvm.ptr
    %lk = layout.addr %s, @settings::@llock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %n = layout.load %s, @settings::@nlisten : !llvm.ptr -> i64
    %full = arith.cmpi uge, %n, %max : i64
    %r = scf.if %full -> (i64) {
      scf.yield %enospc : i64
    } else {
      layout.store %fn, %s, @settings::@fn[%n] : !llvm.ptr, !llvm.ptr
      layout.store %ctx, %s, @settings::@ctx[%n] : !llvm.ptr, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %s, @settings::@nlisten atomic release : i64, !llvm.ptr
      scf.yield %c0 : i64
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return %r : i64
  }
}
