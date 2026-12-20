// Notifications: the store behind the desktop's notification cards, and
// the subscriber that turns system events (core/evbus.mlir) into
// notifications a person reads.
//
// Model (the freedesktop.org Desktop Notifications Specification 1.3's
// semantics, with docs/DESIGN.md's timing).  A notification has an id (1, 2,
// ... never reused), an urgency (NOTICE_LOW, NOTICE_NORMAL,
// NOTICE_CRITICAL of guest/layout/evbus.mlir: the spec's urgency hint), a
// title (the spec's summary) and a body, its source (NOTIFY_SRC_*), the
// monotonic time of its post and last change, and an expiry: critical
// notifications stay until dismissed (the spec: "should not automatically
// expire"; docs/DESIGN.md: they stay until dismissed); the others expire after
// TH_MS_NOTIFY_TIMEOUT (5 s, docs/DESIGN.md) by default, after timeout_ms when
// it is positive, never when it is 0 (the spec's expire_timeout -1 / > 0 /
// 0).  Texts longer than NOTIFY_TITLE / NOTIFY_BODY bytes are cut
// at a UTF-8 character boundary.  The store holds NOTIFY_MAX (16)
// notifications in id order; a post into a full store first removes the
// oldest of the lowest urgency present (GNOME Shell's message tray drops
// its oldest non-critical banners the same way; a critical one goes only
// when every notification is critical).
//
// Events (notify_store_event, the subscriber's mapping).  What a person
// needs to know becomes a notification; what the bar or the OSD shows
// live, or what nobody acts on, stays silent:
//   EV_DEVICE_ADDED / REMOVED   normal, "Device added" / "Device removed",
//       body "virtio-<driver> at <bus>:<dev>.<fn>"
//   EV_DISPLAY_CONNECTED        low, "Display connected" / "Display
//       disconnected"
//   EV_DISPLAY_RESIZED          low, "Display <w>×<h>"
//   EV_LINK_DOWN, EV_DHCP_LOST  normal, "Network disconnected", body "Link
//       down" / "Lost address a.b.c.d"
//   EV_LINK_UP                  low, "Network link up", "Waiting for an
//       address" -- only after a loss was reported
//   EV_DHCP_LEASE               normal, "Network connected", body the
//       address -- only after a loss was reported or when the address
//       changed: the first lease after boot and renewals are silent (macOS
//       and GNOME report no routine connection either)
//   EV_STORE_DEGRADED           normal, "Damaged store copy", body "Block
//       <lba>" (scrub repairs it from the mirror)
//   EV_STORE_ERROR              critical, "Store read error", body "Block
//       <lba>: no intact copy" (EBADMSG) / ": I/O error" (EIO) / ": error
//       <errno>"
//   EV_NOTICE                   its urgency (out of range: normal), title
//       and body as sent (shell `notify`)
//   EV_VOLUME                   silent: the OSD's (desktop/osd.mlir)
//   EV_HOTPLUG, EV_AUDIO_*, EV_NTP_SYNC   silent: the device events
//       report the hot-plug's result, the bar shows audio and the clock
//   any other kind (EV_IP6_ADDR, kinds added later)   silent
// Coalescing.  Each mapped kind belongs to a group (NOTIFY_G_*); while the
// group's notification is still held, the next event of the group updates
// it in place (same id, NOTIFY_CHANGED, expiry restarted) instead of
// adding another: devices count up ("3 devices added", the names
// appended while they fit), store damage and errors count up ("3 store
// read errors", the latest block in the body), the display and the
// network show their latest state.  This is the spec's replaces_id used
// by the server itself, as Notify-OSD's x-canonical-append and dunst's
// stack tags merge a burst into one bubble, and as macOS and GNOME group
// by thread / app.  The urgency of a merged notification is the highest
// it was given, so a critical one stays.  Shell notices are separate
// notifications under a rate limit: the generic cell rate algorithm
// (GCRA, ITU-T I.371; the virtual-scheduling form, one timestamp of state)
// with emission interval NOTIFY_RATE_MS and burst NOTIFY_BURST (Android's
// NotificationManagerService likewise limits an app's enqueue rate); a
// notice over the limit replaces the newest notice still held (counted
// in it), or is dropped and counted when none is.
//
// Listeners: fn(ctx, what, id) with what NOTIFY_ADDED, NOTIFY_CHANGED or
// NOTIFY_REMOVED (expired, dismissed or replaced to make room), called
// after the change, outside the store's lock, in the context that made it
// (the subscriber task, the expiry continuation, or the caller of
// notify_post / notify_dismiss); fn must not block.
//
// Expiry costs nothing while nothing expires: one continuation (work.start,
// no stack of its own) waits on the store's wait object with the earliest
// expiry as its deadline (work.await: one exact timer), or without a
// deadline when every notification is sticky or the store is empty; a
// change that brings an earlier expiry wakes it.  The subscriber is a
// task blocked in evbus_next without a timeout.
//
// Store API (an explicit @notify_store, guest/layout/notify.mlir; a
// zero-filled one is empty; now = monotonic ns):
//   notify_store_post(st, now, urgency, title, tlen, body, blen,
//       timeout_ms) -> id | -EINVAL (urgency not NOTICE_*, a negative
//       length, a null text with a length)
//   notify_store_dismiss(st, id) -> 0 | -ENOENT
//   notify_store_listen(st, fn, ctx) -> 0 | -ENOSPC (NOTIFY_LISTENERS)
//   notify_store_snapshot(st, out, max) -> n | -EINVAL: the first n
//       (<= max) notifications in id order into out (@notification)
//   notify_store_event(st, ev, lost, now) -> id | 0 (silent or dropped) |
//       -EINVAL (st or ev null): maps one @evbus_event; lost (evbus_next's
//       count of events the subscriber missed) is added to the counters
//   notify_store_expire(st, now) -> notifications removed (expiry <= now)
//   notify_store_deadline(st) -> earliest expiry (ns) | 0 (none)
//   notify_store_stats(st, out) out[0] posted, out[1] notices dropped by
//       the rate limit, out[2] bus events lost
// Service (the desktop's one store, static):
//   notify_start() -> 0 | -ENOMEM | -EBUSY (already running): the expiry
//       continuation and the bus subscriber; a failed start keeps what
//       started (the expiry), and may be retried
//   notify_post(urgency, title, tlen, body, blen, timeout_ms) -> id |
//       -EINVAL
//   notify_dismiss(id) -> 0 | -ENOENT
//   notify_listen(fn, ctx) -> 0 | -ENOSPC
//   notify_snapshot(out, max) -> n | -EINVAL
//   notify_bus_listen(fn, ctx) -> 0 | -ENOSPC (NOTIFY_BUS_LISTENERS):
//       fn(ctx, ev) with every bus event the subscriber reads (an
//       @evbus_event valid during the call), after its mapping, in the
//       subscriber task; fn must not block (the OSD and the bar follow
//       EV_VOLUME and EV_NTP_SYNC through it: one bus reader for the
//       desktop)
// Costs: every operation O(NOTIFY_MAX) under the spinlock (a removal moves
// at most 15 records of 368 bytes), plus O(listeners) per change outside
// it; the subscriber O(1) per bus event plus that.
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @evbus_subscribe() -> !llvm.ptr
  llvm.func @evbus_next(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @evbus_unsubscribe(!llvm.ptr)
  llvm.func @sched_detach(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)

  // The service's @notify_store (6256 bytes).
  llvm.mlir.global internal @svc(dense<0> : tensor<782xi64>) {alignment = 64 : i64} : !llvm.array<782 x i64>
  // Bus listeners {lock, count, fn[NOTIFY_BUS_LISTENERS],
  // ctx[NOTIFY_BUS_LISTENERS]}.
  llvm.mlir.global internal @bus(dense<0> : tensor<10xi64>) {alignment = 8 : i64} : !llvm.array<10 x i64>
  // {expiry started, subscriber started}
  llvm.mlir.global internal @started(dense<0> : tensor<2xi64>) {alignment = 8 : i64} : !llvm.array<2 x i64>

  llvm.mlir.global internal constant @s_dev_added("Device added\00")
  llvm.mlir.global internal constant @s_devs_added(" devices added\00")
  llvm.mlir.global internal constant @s_dev_removed("Device removed\00")
  llvm.mlir.global internal constant @s_devs_removed(" devices removed\00")
  llvm.mlir.global internal constant @s_virtio("virtio-\00")
  llvm.mlir.global internal constant @s_virtio_dev("virtio device \00")
  llvm.mlir.global internal constant @s_at(" at \00")
  llvm.mlir.global internal constant @s_sep(", \00")
  llvm.mlir.global internal constant @s_display("Display \00")
  llvm.mlir.global internal constant @s_times("\C3\97\00")
  llvm.mlir.global internal constant @s_disp_on("Display connected\00")
  llvm.mlir.global internal constant @s_disp_off("Display disconnected\00")
  llvm.mlir.global internal constant @s_link_up("Network link up\00")
  llvm.mlir.global internal constant @s_waiting("Waiting for an address\00")
  llvm.mlir.global internal constant @s_net_off("Network disconnected\00")
  llvm.mlir.global internal constant @s_link_down("Link down\00")
  llvm.mlir.global internal constant @s_net_on("Network connected\00")
  llvm.mlir.global internal constant @s_lost_addr("Lost address \00")
  llvm.mlir.global internal constant @s_damage1("Damaged store copy\00")
  llvm.mlir.global internal constant @s_damages(" damaged store copies\00")
  llvm.mlir.global internal constant @s_block("Block \00")
  llvm.mlir.global internal constant @s_err1("Store read error\00")
  llvm.mlir.global internal constant @s_errs(" store read errors\00")
  llvm.mlir.global internal constant @s_badmsg(": no intact copy\00")
  llvm.mlir.global internal constant @s_eio(": I/O error\00")
  llvm.mlir.global internal constant @s_errno(": error \00")
  llvm.mlir.global internal constant @s_hex("0123456789abcdef")
  llvm.mlir.global internal constant @s_read_fail("notify: event bus read failed, error \00")

  //===-- text --------------------------------------------------------------===//

  // The longest prefix of p[0, n) of at most max bytes ending on a UTF-8
  // character boundary.
  func.func private @fit(%p: !llvm.ptr, %n: i64, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %top = arith.constant -64 : i8
    %cont = arith.constant -128 : i8
    %fits = arith.cmpi sle, %n, %max : i64
    %r = scf.if %fits -> (i64) {
      scf.yield %n : i64
    } else {
      %k = scf.while (%k = %max) : (i64) -> i64 {
        %pos = arith.cmpi sgt, %k, %c0 : i64
        %inside = scf.if %pos -> (i1) {
          %q = llvm.getelementptr %p[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %b = llvm.load %q : !llvm.ptr -> i8
          %hi = arith.andi %b, %top : i8
          %isc = arith.cmpi eq, %hi, %cont : i8
          scf.yield %isc : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%inside) %k : i64
      } do {
      ^bb0(%k: i64):
        %k1 = arith.subi %k, %c1 : i64
        scf.yield %k1 : i64
      }
      scf.yield %k : i64
    }
    return %r : i64
  }

  // Appends what fits of src[0, len) to dst[n, cap); returns the new n.
  func.func private @app(%dst: !llvm.ptr, %cap: i64, %n: i64, %src: !llvm.ptr, %len: i64) -> i64 {
    %room = arith.subi %cap, %n : i64
    %m = func.call @fit(%src, %len, %room) : (!llvm.ptr, i64, i64) -> i64
    %d = llvm.getelementptr %dst[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.call @memcpy(%d, %src, %m) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r = arith.addi %n, %m : i64
    return %r : i64
  }

  func.func private @apps(%dst: !llvm.ptr, %cap: i64, %n: i64, %s: !llvm.ptr) -> i64 {
    %l = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
    %r = func.call @app(%dst, %cap, %n, %s, %l) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // v in decimal.
  func.func private @appu(%dst: !llvm.ptr, %cap: i64, %n: i64, %v: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c24 = arith.constant 24 : i64
    %buf = llvm.alloca %c24 x i8 : (i64) -> !llvm.ptr
    %k = llvm.call @fmt_u64(%buf, %c24, %v, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    %r = func.call @app(%dst, %cap, %n, %buf, %k) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // The low w hex digits of v, most significant first.
  func.func private @apphex(%dst: !llvm.ptr, %cap: i64, %n: i64, %v: i64, %w: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c8 = arith.constant 8 : i64
    %hex = llvm.mlir.addressof @s_hex : !llvm.ptr
    %buf = llvm.alloca %c8 x i8 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %w step %c1 : i64 {
      %wi = arith.subi %w, %i : i64
      %sh0 = arith.subi %wi, %c1 : i64
      %sh = arith.muli %sh0, %c4 : i64
      %d0 = arith.shrui %v, %sh : i64
      %d = arith.andi %d0, %c15 : i64
      %hp = llvm.getelementptr %hex[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ch = llvm.load %hp : !llvm.ptr -> i8
      %bp = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %ch, %bp : i8, !llvm.ptr
    }
    %r = func.call @app(%dst, %cap, %n, %buf, %w) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func private @appc(%dst: !llvm.ptr, %cap: i64, %n: i64, %c: i8) -> i64 {
    %c1 = arith.constant 1 : i64
    %b = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    llvm.store %c, %b : i8, !llvm.ptr
    %r = func.call @app(%dst, %cap, %n, %b, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // An IPv4 address (host order) as a.b.c.d.
  func.func private @appip(%dst: !llvm.ptr, %cap: i64, %n: i64, %a: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %dot = arith.constant 46 : i8
    %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%k = %n) -> (i64) : i64 {
      %s0 = arith.muli %i, %c8 : i64
      %sh = arith.subi %c24, %s0 : i64
      %o0 = arith.shrui %a, %sh : i64
      %o = arith.andi %o0, %c255 : i64
      %later = arith.cmpi sgt, %i, %c0 : i64
      %k1 = scf.if %later -> (i64) {
        %kd = func.call @appc(%dst, %cap, %k, %dot) : (!llvm.ptr, i64, i64, i8) -> i64
        scf.yield %kd : i64
      } else {
        scf.yield %k : i64
      }
      %k2 = func.call @appu(%dst, %cap, %k1, %o) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %k2 : i64
    }
    return %r : i64
  }

  //===-- store -------------------------------------------------------------===//

  func.func private @rec(%st: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %r = layout.addr %st, @notify_store::@recs[%i] : !llvm.ptr
    return %r : !llvm.ptr
  }

  func.func private @lock(%st: !llvm.ptr) -> i64 {
    %l = layout.addr %st, @notify_store::@lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
    return %fl : i64
  }

  func.func private @unlock(%st: !llvm.ptr, %fl: i64) {
    %l = layout.addr %st, @notify_store::@lock : !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  // Index of notification id, or -1.
  func.func private @find(%st: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %n = layout.load %st, @notify_store::@n : !llvm.ptr -> i64
    %some = arith.cmpi sgt, %id, %c0 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %p = func.call @rec(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %rid = layout.load %p, @notification::@id : !llvm.ptr -> i64
      %eq = arith.cmpi eq, %rid, %id : i64
      %hit = arith.andi %eq, %some : i1
      %nf = arith.select %hit, %i, %f : i64
      scf.yield %nf : i64
    }
    return %r : i64
  }

  func.func private @remove_at(%st: !llvm.ptr, %i: i64) {
    %c1 = arith.constant 1 : i64
    %n = layout.load %st, @notify_store::@n : !llvm.ptr -> i64
    %i1 = arith.addi %i, %c1 : i64
    %k = arith.subi %n, %i1 : i64
    %sz = layout.size @notification
    %bytes = arith.muli %k, %sz : i64
    %d = func.call @rec(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %s = func.call @rec(%st, %i1) : (!llvm.ptr, i64) -> !llvm.ptr
    %x = llvm.call @memmove(%d, %s, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %n1 = arith.subi %n, %c1 : i64
    layout.store %n1, %st, @notify_store::@n : i64, !llvm.ptr
    return
  }

  // Appends listener event (what, id) to evq[k]; returns k + 1.
  func.func private @push(%evq: !llvm.ptr, %k: i64, %what: i64, %id: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %o = arith.muli %k, %c2 : i64
    %o1 = arith.addi %o, %c1 : i64
    %pw = llvm.getelementptr %evq[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %pi = llvm.getelementptr %evq[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %what, %pw : i64, !llvm.ptr
    llvm.store %id, %pi : i64, !llvm.ptr
    %r = arith.addi %k, %c1 : i64
    return %r : i64
  }

  // Calls every listener for the k events of evq (outside the lock).
  func.func private @dispatch(%st: !llvm.ptr, %evq: !llvm.ptr, %k: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %np = layout.addr %st, @notify_store::@nlisten : !llvm.ptr
    %nl = llvm.load %np atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    scf.for %e = %c0 to %k step %c1 : i64 {
      %o = arith.muli %e, %c2 : i64
      %o1 = arith.addi %o, %c1 : i64
      %pw = llvm.getelementptr %evq[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pi = llvm.getelementptr %evq[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %what = llvm.load %pw : !llvm.ptr -> i64
      %id = llvm.load %pi : !llvm.ptr -> i64
      scf.for %l = %c0 to %nl step %c1 : i64 {
        %f = layout.load %st, @notify_store::@fn[%l] : !llvm.ptr -> !llvm.ptr
        %x = layout.load %st, @notify_store::@ctx[%l] : !llvm.ptr -> !llvm.ptr
        llvm.call %f(%x, %what, %id) : !llvm.ptr, (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  // A listener event queue: room for every record's removal and two more.
  func.func private @evq_bytes() -> i64 {
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %max = layout.constant @NOTIFY_MAX
    %n = arith.addi %max, %c2 : i64
    %b = arith.muli %n, %c16 : i64
    return %b : i64
  }

  // The expiry of a notification posted at now (0: until dismissed).
  func.func private @expiry_of(%now: i64, %urg: i64, %ms: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %mega = arith.constant 1000000 : i64
    %crit = layout.constant @NOTICE_CRITICAL
    %dflt = layout.constant @TH_MS_NOTIFY_TIMEOUT
    %isc = arith.cmpi eq, %urg, %crit : i64
    %neg = arith.cmpi slt, %ms, %c0 : i64
    %v = arith.select %neg, %dflt, %ms : i64
    %zero = arith.cmpi eq, %v, %c0 : i64
    %sticky = arith.ori %isc, %zero : i1
    %ns = arith.muli %v, %mega : i64
    %at = arith.addi %now, %ns : i64
    %r = arith.select %sticky, %c0, %at : i64
    return %r : i64
  }

  // The earliest expiry held (0: none).
  func.func private @earliest(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = arith.constant 9223372036854775807 : i64
    %n = layout.load %st, @notify_store::@n : !llvm.ptr -> i64
    %m = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %max) -> (i64) : i64 {
      %p = func.call @rec(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %e = layout.load %p, @notification::@expires : !llvm.ptr -> i64
      %has = arith.cmpi sgt, %e, %c0 : i64
      %lt = arith.cmpi slt, %e, %acc : i64
      %take = arith.andi %has, %lt : i1
      %v = arith.select %take, %e, %acc : i64
      scf.yield %v : i64
    }
    %none = arith.cmpi eq, %m, %max : i64
    %r = arith.select %none, %c0, %m : i64
    return %r : i64
  }

  // Writes title and body (cut to fit) into p.
  func.func private @set_text(%p: !llvm.ptr, %t: !llvm.ptr, %tlen: i64, %b: !llvm.ptr, %blen: i64) {
    %tcap = layout.constant @NOTIFY_TITLE
    %bcap = layout.constant @NOTIFY_BODY
    %tl = func.call @fit(%t, %tlen, %tcap) : (!llvm.ptr, i64, i64) -> i64
    %bl = func.call @fit(%b, %blen, %bcap) : (!llvm.ptr, i64, i64) -> i64
    %td = layout.addr %p, @notification::@title : !llvm.ptr
    %bd = layout.addr %p, @notification::@body : !llvm.ptr
    %x = llvm.call @memmove(%td, %t, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %y = llvm.call @memmove(%bd, %b, %bl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %tl, %p, @notification::@tlen : i64, !llvm.ptr
    layout.store %bl, %p, @notification::@blen : i64, !llvm.ptr
    return
  }

  // Under the lock: updates the notification at index live (>= 0) or adds
  // one (making room first), recording listener events in evq from k on.
  // Returns (id, k', wake): wake when its expiry is earlier than the
  // expiry loop's deadline.
  func.func private @upsert(%st: !llvm.ptr, %now: i64, %evq: !llvm.ptr, %k: i64, %live: i64, %src: i64, %group: i64, %urg: i64, %t: !llvm.ptr, %tlen: i64, %b: !llvm.ptr, %blen: i64, %count: i64, %ms: i64) -> (i64, i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = layout.constant @NOTIFY_MAX
    %added = layout.constant @NOTIFY_ADDED
    %changed = layout.constant @NOTIFY_CHANGED
    %removed = layout.constant @NOTIFY_REMOVED
    %gnone = layout.constant @NOTIFY_G_NONE
    %big = arith.constant 9223372036854775807 : i64
    %has = arith.cmpi sge, %live, %c0 : i64
    %r:2 = scf.if %has -> (!llvm.ptr, i64) {
      %p = func.call @rec(%st, %live) : (!llvm.ptr, i64) -> !llvm.ptr
      %id = layout.load %p, @notification::@id : !llvm.ptr -> i64
      %k1 = func.call @push(%evq, %k, %changed, %id) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %p, %k1 : !llvm.ptr, i64
    } else {
      %n = layout.load %st, @notify_store::@n : !llvm.ptr -> i64
      %full = arith.cmpi sge, %n, %max : i64
      %k1 = scf.if %full -> (i64) {
        // The oldest of the lowest urgency (records are in id order).
        %v:2 = scf.for %i = %c0 to %n step %c1 iter_args(%vi = %c0, %vu = %big) -> (i64, i64) : i64 {
          %q = func.call @rec(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %u = layout.load %q, @notification::@urgency : !llvm.ptr -> i64
          %lower = arith.cmpi slt, %u, %vu : i64
          %ni = arith.select %lower, %i, %vi : i64
          %nu = arith.select %lower, %u, %vu : i64
          scf.yield %ni, %nu : i64, i64
        }
        %q = func.call @rec(%st, %v#0) : (!llvm.ptr, i64) -> !llvm.ptr
        %vid = layout.load %q, @notification::@id : !llvm.ptr -> i64
        func.call @remove_at(%st, %v#0) : (!llvm.ptr, i64) -> ()
        %kr = func.call @push(%evq, %k, %removed, %vid) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %kr : i64
      } else {
        scf.yield %k : i64
      }
      %n2 = layout.load %st, @notify_store::@n : !llvm.ptr -> i64
      %p = func.call @rec(%st, %n2) : (!llvm.ptr, i64) -> !llvm.ptr
      %n3 = arith.addi %n2, %c1 : i64
      layout.store %n3, %st, @notify_store::@n : i64, !llvm.ptr
      %last = layout.load %st, @notify_store::@last_id : !llvm.ptr -> i64
      %id = arith.addi %last, %c1 : i64
      layout.store %id, %st, @notify_store::@last_id : i64, !llvm.ptr
      %posted = layout.load %st, @notify_store::@posted : !llvm.ptr -> i64
      %posted1 = arith.addi %posted, %c1 : i64
      layout.store %posted1, %st, @notify_store::@posted : i64, !llvm.ptr
      layout.store %id, %p, @notification::@id : i64, !llvm.ptr
      layout.store %now, %p, @notification::@time : i64, !llvm.ptr
      layout.store %src, %p, @notification::@source : i64, !llvm.ptr
      layout.store %group, %p, @notification::@group : i64, !llvm.ptr
      %k2 = func.call @push(%evq, %k1, %added, %id) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %p, %k2 : !llvm.ptr, i64
    }
    %exp = func.call @expiry_of(%now, %urg, %ms) : (i64, i64, i64) -> i64
    layout.store %urg, %r#0, @notification::@urgency : i64, !llvm.ptr
    layout.store %now, %r#0, @notification::@updated : i64, !llvm.ptr
    layout.store %exp, %r#0, @notification::@expires : i64, !llvm.ptr
    layout.store %count, %r#0, @notification::@count : i64, !llvm.ptr
    func.call @set_text(%r#0, %t, %tlen, %b, %blen) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %id = layout.load %r#0, @notification::@id : !llvm.ptr -> i64
    %grouped = arith.cmpi ne, %group, %gnone : i64
    scf.if %grouped {
      %ga = layout.addr %st, @notify_store::@groups[%group] : !llvm.ptr
      layout.store %id, %ga, @notify_group::@id : i64, !llvm.ptr
    }
    %armed = layout.load %st, @notify_store::@armed : !llvm.ptr -> i64
    %expires = arith.cmpi sgt, %exp, %c0 : i64
    %unarmed = arith.cmpi eq, %armed, %c0 : i64
    %sooner = arith.cmpi slt, %exp, %armed : i64
    %either = arith.ori %unarmed, %sooner : i1
    %wake = arith.andi %expires, %either : i1
    return %id, %r#1, %wake : i64, i64, i1
  }

  // After the lock: listeners, then the expiry loop when it must re-arm.
  func.func private @finish(%st: !llvm.ptr, %evq: !llvm.ptr, %k: i64, %wake: i1) {
    %c0 = arith.constant 0 : i64
    func.call @dispatch(%st, %evq, %k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    scf.if %wake {
      %w = layout.addr %st, @notify_store::@wake : !llvm.ptr
      work.wake %w, %c0
    }
    return
  }

  // Argument check of post.
  func.func private @valid(%urg: i64, %t: !llvm.ptr, %tlen: i64, %b: !llvm.ptr, %blen: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lo = layout.constant @NOTICE_LOW
    %hi = layout.constant @NOTICE_CRITICAL
    %u0 = arith.cmpi sge, %urg, %lo : i64
    %u1 = arith.cmpi sle, %urg, %hi : i64
    %t0 = arith.cmpi sge, %tlen, %c0 : i64
    %b0 = arith.cmpi sge, %blen, %c0 : i64
    %tn = llvm.icmp "eq" %t, %null : !llvm.ptr
    %bn = llvm.icmp "eq" %b, %null : !llvm.ptr
    %tz = arith.cmpi eq, %tlen, %c0 : i64
    %bz = arith.cmpi eq, %blen, %c0 : i64
    %tnot = arith.xori %tn, %tz : i1
    %tbad = arith.andi %tn, %tnot : i1
    %bnot = arith.xori %bn, %bz : i1
    %bbad = arith.andi %bn, %bnot : i1
    %true = arith.constant true
    %tok = arith.xori %tbad, %true : i1
    %bok = arith.xori %bbad, %true : i1
    %a = arith.andi %u0, %u1 : i1
    %b1 = arith.andi %t0, %b0 : i1
    %c = arith.andi %tok, %bok : i1
    %ab = arith.andi %a, %b1 : i1
    %r = arith.andi %ab, %c : i1
    return %r : i1
  }

  func.func @notify_store_post(%st: !llvm.ptr, %now: i64, %urg: i64, %t: !llvm.ptr, %tlen: i64, %b: !llvm.ptr, %blen: i64, %ms: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %src = layout.constant @NOTIFY_SRC_APP
    %g = layout.constant @NOTIFY_G_NONE
    %ok = func.call @valid(%urg, %t, %tlen, %b, %blen) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %r = scf.if %ok -> (i64) {
      %qb = func.call @evq_bytes() : () -> i64
      %evq = llvm.alloca %qb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %fl = func.call @lock(%st) : (!llvm.ptr) -> i64
      %u:3 = func.call @upsert(%st, %now, %evq, %c0, %m1, %src, %g, %urg, %t, %tlen, %b, %blen, %c1, %ms) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> (i64, i64, i1)
      func.call @unlock(%st, %fl) : (!llvm.ptr, i64) -> ()
      func.call @finish(%st, %evq, %u#1, %u#2) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
      scf.yield %u#0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }



  func.func @notify_store_dismiss(%st: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enoent = arith.constant -2 : i64
    %false = arith.constant false
    %removed = layout.constant @NOTIFY_REMOVED
    %qb = func.call @evq_bytes() : () -> i64
    %evq = llvm.alloca %qb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %fl = func.call @lock(%st) : (!llvm.ptr) -> i64
    %i = func.call @find(%st, %id) : (!llvm.ptr, i64) -> i64
    %held = arith.cmpi sge, %i, %c0 : i64
    scf.if %held {
      func.call @remove_at(%st, %i) : (!llvm.ptr, i64) -> ()
    }
    func.call @unlock(%st, %fl) : (!llvm.ptr, i64) -> ()
    %r = scf.if %held -> (i64) {
      %k = func.call @push(%evq, %c0, %removed, %id) : (!llvm.ptr, i64, i64, i64) -> i64
      func.call @finish(%st, %evq, %k, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %enoent : i64
    }
    return %r : i64
  }

  func.func @notify_store_listen(%st: !llvm.ptr, %fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enospc = arith.constant -28 : i64
    %max = layout.constant @NOTIFY_LISTENERS
    %fl = func.call @lock(%st) : (!llvm.ptr) -> i64
    %np = layout.addr %st, @notify_store::@nlisten : !llvm.ptr
    %n = llvm.load %np : !llvm.ptr -> i64
    %full = arith.cmpi sge, %n, %max : i64
    %r = scf.if %full -> (i64) {
      scf.yield %enospc : i64
    } else {
      layout.store %fn, %st, @notify_store::@fn[%n] : !llvm.ptr, !llvm.ptr
      layout.store %ctx, %st, @notify_store::@ctx[%n] : !llvm.ptr, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      llvm.store %n1, %np atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      scf.yield %c0 : i64
    }
    func.call @unlock(%st, %fl) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  func.func @notify_store_snapshot(%st: !llvm.ptr, %out: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %neg = arith.cmpi slt, %max, %c0 : i64
    %noout = llvm.icmp "eq" %out, %null : !llvm.ptr
    %some = arith.cmpi sgt, %max, %c0 : i64
    %nowhere = arith.andi %noout, %some : i1
    %bad = arith.ori %neg, %nowhere : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %fl = func.call @lock(%st) : (!llvm.ptr) -> i64
      %n = layout.load %st, @notify_store::@n : !llvm.ptr -> i64
      %m = arith.minsi %n, %max : i64
      %sz = layout.size @notification
      %bytes = arith.muli %m, %sz : i64
      %src = func.call @rec(%st, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = llvm.call @memcpy(%out, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      func.call @unlock(%st, %fl) : (!llvm.ptr, i64) -> ()
      scf.yield %m : i64
    }
    return %r : i64
  }

  func.func @notify_store_expire(%st: !llvm.ptr, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %removed = layout.constant @NOTIFY_REMOVED
    %qb = func.call @evq_bytes() : () -> i64
    %evq = llvm.alloca %qb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %fl = func.call @lock(%st) : (!llvm.ptr) -> i64
    %r:2 = scf.while (%i = %c0, %k = %c0) : (i64, i64) -> (i64, i64) {
      %n = layout.load %st, @notify_store::@n : !llvm.ptr -> i64
      %more = arith.cmpi slt, %i, %n : i64
      scf.condition(%more) %i, %k : i64, i64
    } do {
    ^bb0(%i: i64, %k: i64):
      %p = func.call @rec(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %e = layout.load %p, @notification::@expires : !llvm.ptr -> i64
      %has = arith.cmpi sgt, %e, %c0 : i64
      %past = arith.cmpi sle, %e, %now : i64
      %due = arith.andi %has, %past : i1
      %nx:2 = scf.if %due -> (i64, i64) {
        %id = layout.load %p, @notification::@id : !llvm.ptr -> i64
        func.call @remove_at(%st, %i) : (!llvm.ptr, i64) -> ()
        %k1 = func.call @push(%evq, %k, %removed, %id) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %i, %k1 : i64, i64
      } else {
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1, %k : i64, i64
      }
      scf.yield %nx#0, %nx#1 : i64, i64
    }
    func.call @unlock(%st, %fl) : (!llvm.ptr, i64) -> ()
    func.call @finish(%st, %evq, %r#1, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    return %r#1 : i64
  }

  func.func @notify_store_deadline(%st: !llvm.ptr) -> i64 {
    %fl = func.call @lock(%st) : (!llvm.ptr) -> i64
    %d = func.call @earliest(%st) : (!llvm.ptr) -> i64
    func.call @unlock(%st, %fl) : (!llvm.ptr, i64) -> ()
    return %d : i64
  }

  func.func @notify_store_stats(%st: !llvm.ptr, %out: !llvm.ptr) {
    %fl = func.call @lock(%st) : (!llvm.ptr) -> i64
    %a = layout.load %st, @notify_store::@posted : !llvm.ptr -> i64
    %b = layout.load %st, @notify_store::@dropped : !llvm.ptr -> i64
    %c = layout.load %st, @notify_store::@lost : !llvm.ptr -> i64
    func.call @unlock(%st, %fl) : (!llvm.ptr, i64) -> ()
    %p1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %a, %out : i64, !llvm.ptr
    llvm.store %b, %p1 : i64, !llvm.ptr
    llvm.store %c, %p2 : i64, !llvm.ptr
    return
  }

  //===-- events ------------------------------------------------------------===//

  // The group, source and urgency of an event's notification (group -1:
  // silent), updating the network state it tracks (under the lock).
  func.func private @classify(%st: !llvm.ptr, %ev: !llvm.ptr) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %low = layout.constant @NOTICE_LOW
    %normal = layout.constant @NOTICE_NORMAL
    %crit = layout.constant @NOTICE_CRITICAL
    %sdev = layout.constant @NOTIFY_SRC_DEVICES
    %sdisp = layout.constant @NOTIFY_SRC_DISPLAY
    %snet = layout.constant @NOTIFY_SRC_NETWORK
    %sstore = layout.constant @NOTIFY_SRC_STORE
    %sshell = layout.constant @NOTIFY_SRC_SHELL
    %gadd = layout.constant @NOTIFY_G_DEV_ADDED
    %grem = layout.constant @NOTIFY_G_DEV_REMOVED
    %gdisp = layout.constant @NOTIFY_G_DISPLAY
    %gnet = layout.constant @NOTIFY_G_NETWORK
    %gdmg = layout.constant @NOTIFY_G_STORE_DAMAGE
    %gerr = layout.constant @NOTIFY_G_STORE_ERROR
    %gnot = layout.constant @NOTIFY_G_NOTICE
    %kind = layout.load %ev, @evbus_event::@kind : !llvm.ptr -> i64
    %a = layout.load %ev, @evbus_event::@a : !llvm.ptr -> i64
    %lost = layout.load %st, @notify_store::@net_lost : !llvm.ptr -> i64
    %addr = layout.load %st, @notify_store::@net_addr : !llvm.ptr -> i64
    %waslost = arith.cmpi ne, %lost, %c0 : i64
    %ki = arith.index_cast %kind : i64 to index
    %r:3 = scf.index_switch %ki -> i64, i64, i64
    case 1 {
      scf.yield %gadd, %sdev, %normal : i64, i64, i64
    }
    case 2 {
      scf.yield %grem, %sdev, %normal : i64, i64, i64
    }
    case 4 {
      scf.yield %gdisp, %sdisp, %low : i64, i64, i64
    }
    case 5 {
      scf.yield %gdisp, %sdisp, %low : i64, i64, i64
    }
    case 6 {
      %g = arith.select %waslost, %gnet, %m1 : i64
      scf.yield %g, %snet, %low : i64, i64, i64
    }
    case 7 {
      layout.store %c1, %st, @notify_store::@net_lost : i64, !llvm.ptr
      scf.yield %gnet, %snet, %normal : i64, i64, i64
    }
    case 8 {
      %known = arith.cmpi ne, %addr, %c0 : i64
      %other = arith.cmpi ne, %addr, %a : i64
      %moved = arith.andi %known, %other : i1
      %tell = arith.ori %waslost, %moved : i1
      layout.store %c0, %st, @notify_store::@net_lost : i64, !llvm.ptr
      layout.store %a, %st, @notify_store::@net_addr : i64, !llvm.ptr
      %g = arith.select %tell, %gnet, %m1 : i64
      scf.yield %g, %snet, %normal : i64, i64, i64
    }
    case 9 {
      layout.store %c1, %st, @notify_store::@net_lost : i64, !llvm.ptr
      layout.store %c0, %st, @notify_store::@net_addr : i64, !llvm.ptr
      scf.yield %gnet, %snet, %normal : i64, i64, i64
    }
    case 11 {
      scf.yield %gdmg, %sstore, %normal : i64, i64, i64
    }
    case 12 {
      scf.yield %gerr, %sstore, %crit : i64, i64, i64
    }
    case 15 {
      %u0 = arith.cmpi sge, %a, %low : i64
      %u1 = arith.cmpi sle, %a, %crit : i64
      %u = arith.andi %u0, %u1 : i1
      %urg = arith.select %u, %a, %normal : i64
      scf.yield %gnot, %sshell, %urg : i64, i64, i64
    }
    default {
      scf.yield %m1, %c0, %c0 : i64, i64, i64
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }

  // "<count><suffix>" when count > 1, else one.
  func.func private @counted(%dst: !llvm.ptr, %cap: i64, %count: i64, %one: !llvm.ptr, %suffix: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %many = arith.cmpi sgt, %count, %c1 : i64
    %r = scf.if %many -> (i64) {
      %n = func.call @appu(%dst, %cap, %c0, %count) : (!llvm.ptr, i64, i64, i64) -> i64
      %m = func.call @apps(%dst, %cap, %n, %suffix) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %m : i64
    } else {
      %m = func.call @apps(%dst, %cap, %c0, %one) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %m : i64
    }
    return %r : i64
  }

  // A device event's body: the held notification's body (live, or null)
  // with ", virtio-<driver> at bb:dd.f" appended when it fits whole.
  func.func private @device_body(%bb: !llvm.ptr, %cap: i64, %live: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c31 = arith.constant 31 : i64
    %c255 = arith.constant 255 : i64
    %c64 = arith.constant 64 : i64
    %colon = arith.constant 58 : i8
    %dot = arith.constant 46 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %piece = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %tlen = layout.load %ev, @evbus_event::@tlen : !llvm.ptr -> i64
    %text = layout.addr %ev, @evbus_event::@text : !llvm.ptr
    %a = layout.load %ev, @evbus_event::@a : !llvm.ptr -> i64
    %bdf = layout.load %ev, @evbus_event::@b : !llvm.ptr -> i64
    %named = arith.cmpi sgt, %tlen, %c0 : i64
    %p0 = scf.if %named -> (i64) {
      %v = llvm.mlir.addressof @s_virtio : !llvm.ptr
      %n = func.call @apps(%piece, %c64, %c0, %v) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %m = func.call @app(%piece, %c64, %n, %text, %tlen) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %m : i64
    } else {
      %v = llvm.mlir.addressof @s_virtio_dev : !llvm.ptr
      %n = func.call @apps(%piece, %c64, %c0, %v) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %m = func.call @appu(%piece, %c64, %n, %a) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %m : i64
    }
    %at = llvm.mlir.addressof @s_at : !llvm.ptr
    %p1 = func.call @apps(%piece, %c64, %p0, %at) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %bus0 = arith.shrui %bdf, %c8 : i64
    %bus = arith.andi %bus0, %c255 : i64
    %dev0 = arith.shrui %bdf, %c3 : i64
    %dev = arith.andi %dev0, %c31 : i64
    %fn = arith.andi %bdf, %c7 : i64
    %p2 = func.call @apphex(%piece, %c64, %p1, %bus, %c2) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %p3 = func.call @appc(%piece, %c64, %p2, %colon) : (!llvm.ptr, i64, i64, i8) -> i64
    %p4 = func.call @apphex(%piece, %c64, %p3, %dev, %c2) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %p5 = func.call @appc(%piece, %c64, %p4, %dot) : (!llvm.ptr, i64, i64, i8) -> i64
    %plen = func.call @apphex(%piece, %c64, %p5, %fn, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %has = llvm.icmp "ne" %live, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %lb = layout.addr %live, @notification::@body : !llvm.ptr
      %ll = layout.load %live, @notification::@blen : !llvm.ptr -> i64
      %n = func.call @app(%bb, %cap, %c0, %lb, %ll) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %need0 = arith.addi %n, %c2 : i64
      %need = arith.addi %need0, %plen : i64
      %fits = arith.cmpi sle, %need, %cap : i64
      %m = scf.if %fits -> (i64) {
        %sep = llvm.mlir.addressof @s_sep : !llvm.ptr
        %n1 = func.call @apps(%bb, %cap, %n, %sep) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
        %n2 = func.call @app(%bb, %cap, %n1, %piece, %plen) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %n2 : i64
      } else {
        scf.yield %n : i64
      }
      scf.yield %m : i64
    } else {
      %n = func.call @app(%bb, %cap, %c0, %piece, %plen) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %n : i64
    }
    return %r : i64
  }

  // "Block <lba>" and, for an error, its cause.
  func.func private @store_body(%bb: !llvm.ptr, %cap: i64, %lba: i64, %err: i64, %iserr: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %ebadmsg = arith.constant -74 : i64
    %eio = arith.constant -5 : i64
    %blk = llvm.mlir.addressof @s_block : !llvm.ptr
    %n0 = func.call @apps(%bb, %cap, %c0, %blk) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %n1 = func.call @appu(%bb, %cap, %n0, %lba) : (!llvm.ptr, i64, i64, i64) -> i64
    %r = scf.if %iserr -> (i64) {
      %isbad = arith.cmpi eq, %err, %ebadmsg : i64
      %isio = arith.cmpi eq, %err, %eio : i64
      %m = scf.if %isbad -> (i64) {
        %s = llvm.mlir.addressof @s_badmsg : !llvm.ptr
        %n2 = func.call @apps(%bb, %cap, %n1, %s) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
        scf.yield %n2 : i64
      } else {
        %m2 = scf.if %isio -> (i64) {
          %s = llvm.mlir.addressof @s_eio : !llvm.ptr
          %n2 = func.call @apps(%bb, %cap, %n1, %s) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
          scf.yield %n2 : i64
        } else {
          %s = llvm.mlir.addressof @s_errno : !llvm.ptr
          %n2 = func.call @apps(%bb, %cap, %n1, %s) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
          %pe = arith.subi %c0, %err : i64
          %n3 = func.call @appu(%bb, %cap, %n2, %pe) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %n3 : i64
        }
        scf.yield %m2 : i64
      }
      scf.yield %m : i64
    } else {
      scf.yield %n1 : i64
    }
    return %r : i64
  }

  // The title and body of an event's notification into tb / bb given the
  // held notification of its group (live, or null) and its new count.
  func.func private @compose(%ev: !llvm.ptr, %live: !llvm.ptr, %count: i64, %tb: !llvm.ptr, %bb: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %false = arith.constant false
    %tcap = layout.constant @NOTIFY_TITLE
    %bcap = layout.constant @NOTIFY_BODY
    %kind = layout.load %ev, @evbus_event::@kind : !llvm.ptr -> i64
    %a = layout.load %ev, @evbus_event::@a : !llvm.ptr -> i64
    %b = layout.load %ev, @evbus_event::@b : !llvm.ptr -> i64
    %ki = arith.index_cast %kind : i64 to index
    %r:2 = scf.index_switch %ki -> i64, i64
    case 1 {
      %one = llvm.mlir.addressof @s_dev_added : !llvm.ptr
      %many = llvm.mlir.addressof @s_devs_added : !llvm.ptr
      %t = func.call @counted(%tb, %tcap, %count, %one, %many) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %d = func.call @device_body(%bb, %bcap, %live, %ev) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %t, %d : i64, i64
    }
    case 2 {
      %one = llvm.mlir.addressof @s_dev_removed : !llvm.ptr
      %many = llvm.mlir.addressof @s_devs_removed : !llvm.ptr
      %t = func.call @counted(%tb, %tcap, %count, %one, %many) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %d = func.call @device_body(%bb, %bcap, %live, %ev) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %t, %d : i64, i64
    }
    case 4 {
      %on = arith.cmpi ne, %b, %c0 : i64
      %son = llvm.mlir.addressof @s_disp_on : !llvm.ptr
      %soff = llvm.mlir.addressof @s_disp_off : !llvm.ptr
      %s = arith.select %on, %son, %soff : !llvm.ptr
      %t = func.call @apps(%tb, %tcap, %c0, %s) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %t, %c0 : i64, i64
    }
    case 5 {
      %sd = llvm.mlir.addressof @s_display : !llvm.ptr
      %sx = llvm.mlir.addressof @s_times : !llvm.ptr
      %t0 = func.call @apps(%tb, %tcap, %c0, %sd) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %t1 = func.call @appu(%tb, %tcap, %t0, %a) : (!llvm.ptr, i64, i64, i64) -> i64
      %t2 = func.call @apps(%tb, %tcap, %t1, %sx) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %t3 = func.call @appu(%tb, %tcap, %t2, %b) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %t3, %c0 : i64, i64
    }
    case 6 {
      %st = llvm.mlir.addressof @s_link_up : !llvm.ptr
      %sb = llvm.mlir.addressof @s_waiting : !llvm.ptr
      %t = func.call @apps(%tb, %tcap, %c0, %st) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %d = func.call @apps(%bb, %bcap, %c0, %sb) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %t, %d : i64, i64
    }
    case 7 {
      %st = llvm.mlir.addressof @s_net_off : !llvm.ptr
      %sb = llvm.mlir.addressof @s_link_down : !llvm.ptr
      %t = func.call @apps(%tb, %tcap, %c0, %st) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %d = func.call @apps(%bb, %bcap, %c0, %sb) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %t, %d : i64, i64
    }
    case 8 {
      %st = llvm.mlir.addressof @s_net_on : !llvm.ptr
      %t = func.call @apps(%tb, %tcap, %c0, %st) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %d = func.call @appip(%bb, %bcap, %c0, %a) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %t, %d : i64, i64
    }
    case 9 {
      %st = llvm.mlir.addressof @s_net_off : !llvm.ptr
      %sb = llvm.mlir.addressof @s_lost_addr : !llvm.ptr
      %t = func.call @apps(%tb, %tcap, %c0, %st) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %d0 = func.call @apps(%bb, %bcap, %c0, %sb) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %d = func.call @appip(%bb, %bcap, %d0, %a) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %t, %d : i64, i64
    }
    case 11 {
      %one = llvm.mlir.addressof @s_damage1 : !llvm.ptr
      %many = llvm.mlir.addressof @s_damages : !llvm.ptr
      %t = func.call @counted(%tb, %tcap, %count, %one, %many) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %d = func.call @store_body(%bb, %bcap, %a, %b, %false) : (!llvm.ptr, i64, i64, i64, i1) -> i64
      scf.yield %t, %d : i64, i64
    }
    case 12 {
      %one = llvm.mlir.addressof @s_err1 : !llvm.ptr
      %many = llvm.mlir.addressof @s_errs : !llvm.ptr
      %t = func.call @counted(%tb, %tcap, %count, %one, %many) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %d = func.call @store_body(%bb, %bcap, %a, %b, %true) : (!llvm.ptr, i64, i64, i64, i1) -> i64
      scf.yield %t, %d : i64, i64
    }
    case 15 {
      // EV_NOTICE: title = text[0, b), body = the rest.
      %tlen = layout.load %ev, @evbus_event::@tlen : !llvm.ptr -> i64
      %text = layout.addr %ev, @evbus_event::@text : !llvm.ptr
      %b0 = arith.maxsi %b, %c0 : i64
      %split = arith.minsi %b0, %tlen : i64
      %t = func.call @app(%tb, %tcap, %c0, %text, %split) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %rest = llvm.getelementptr %text[%split] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rl = arith.subi %tlen, %split : i64
      %d = func.call @app(%bb, %bcap, %c0, %rest, %rl) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %t, %d : i64, i64
    }
    default {
      // Kinds classify leaves silent (EV_HOTPLUG, EV_NTP_SYNC, EV_VOLUME,
      // EV_AUDIO_*, EV_IP6_ADDR, and any kind added later) never get here.
      scf.yield %c0, %c0 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // GCRA (virtual scheduling) for group g at now: true when the event
  // conforms (and is charged), false over the limit.
  func.func private @gcra(%st: !llvm.ptr, %g: i64, %now: i64) -> i1 {
    %mega = arith.constant 1000000 : i64
    %c1 = arith.constant 1 : i64
    %rate = layout.constant @NOTIFY_RATE_MS
    %burst = layout.constant @NOTIFY_BURST
    %t = arith.muli %rate, %mega : i64
    %b1 = arith.subi %burst, %c1 : i64
    %tau = arith.muli %b1, %t : i64
    %ga = layout.addr %st, @notify_store::@groups[%g] : !llvm.ptr
    %tat = layout.load %ga, @notify_group::@tat : !llvm.ptr -> i64
    %limit = arith.subi %tat, %tau : i64
    %ok = arith.cmpi sge, %now, %limit : i64
    scf.if %ok {
      %base = arith.maxsi %tat, %now : i64
      %next = arith.addi %base, %t : i64
      layout.store %next, %ga, @notify_group::@tat : i64, !llvm.ptr
    }
    return %ok : i1
  }

  func.func @notify_store_event(%st: !llvm.ptr, %ev: !llvm.ptr, %lost: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gnot = layout.constant @NOTIFY_G_NOTICE
    %tcap = layout.constant @NOTIFY_TITLE
    %bcap = layout.constant @NOTIFY_BODY
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    %noev = llvm.icmp "eq" %ev, %null : !llvm.ptr
    %bad = arith.ori %nost, %noev : i1
    cf.cond_br %bad, ^ret(%einval : i64), ^go
  ^go:
    %qb = func.call @evq_bytes() : () -> i64
    %evq = llvm.alloca %qb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tb = llvm.alloca %tcap x i8 : (i64) -> !llvm.ptr
    %bb = llvm.alloca %bcap x i8 : (i64) -> !llvm.ptr
    %fl = func.call @lock(%st) : (!llvm.ptr) -> i64
    %lp = layout.load %st, @notify_store::@lost : !llvm.ptr -> i64
    %pos = arith.maxsi %lost, %c0 : i64
    %lp1 = arith.addi %lp, %pos : i64
    layout.store %lp1, %st, @notify_store::@lost : i64, !llvm.ptr
    %cls:3 = func.call @classify(%st, %ev) : (!llvm.ptr, !llvm.ptr) -> (i64, i64, i64)
    %silent = arith.cmpi slt, %cls#0, %c0 : i64
    cf.cond_br %silent, ^quiet, ^group
  ^group:
    %ga = layout.addr %st, @notify_store::@groups[%cls#0] : !llvm.ptr
    %gid = layout.load %ga, @notify_group::@id : !llvm.ptr -> i64
    %li = func.call @find(%st, %gid) : (!llvm.ptr, i64) -> i64
    %isnot = arith.cmpi eq, %cls#0, %gnot : i64
    cf.cond_br %isnot, ^notice, ^merge(%li : i64)
  ^notice:
    // A conforming notice is a notification of its own; one over the
    // limit replaces the newest notice held, or is dropped.
    %conf = func.call @gcra(%st, %cls#0, %now) : (!llvm.ptr, i64, i64) -> i1
    %held = arith.cmpi sge, %li, %c0 : i64
    cf.cond_br %conf, ^merge(%m1 : i64), ^over
  ^over:
    cf.cond_br %held, ^merge(%li : i64), ^drop
  ^drop:
    %dr = layout.load %st, @notify_store::@dropped : !llvm.ptr -> i64
    %dr1 = arith.addi %dr, %c1 : i64
    layout.store %dr1, %st, @notify_store::@dropped : i64, !llvm.ptr
    cf.br ^quiet
  ^merge(%live: i64):
    %has = arith.cmpi sge, %live, %c0 : i64
    %lr = scf.if %has -> (!llvm.ptr) {
      %p = func.call @rec(%st, %live) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.yield %p : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    %cu:2 = scf.if %has -> (i64, i64) {
      %n = layout.load %lr, @notification::@count : !llvm.ptr -> i64
      %u = layout.load %lr, @notification::@urgency : !llvm.ptr -> i64
      %n1 = arith.addi %n, %c1 : i64
      %um = arith.maxsi %u, %cls#2 : i64
      scf.yield %n1, %um : i64, i64
    } else {
      scf.yield %c1, %cls#2 : i64, i64
    }
    %tx:2 = func.call @compose(%ev, %lr, %cu#0, %tb, %bb) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
    %u:3 = func.call @upsert(%st, %now, %evq, %c0, %live, %cls#1, %cls#0, %cu#1, %tb, %tx#0, %bb, %tx#1, %cu#0, %m1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> (i64, i64, i1)
    func.call @unlock(%st, %fl) : (!llvm.ptr, i64) -> ()
    func.call @finish(%st, %evq, %u#1, %u#2) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    cf.br ^ret(%u#0 : i64)
  ^quiet:
    func.call @unlock(%st, %fl) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  //===-- service -----------------------------------------------------------===//

  // Expiry loop: removes what is due, then waits for the earliest expiry
  // (or a change that brings an earlier one).
  func.func private @expiry(%st: !llvm.ptr) attributes {work.continuation} {
    %c0 = arith.constant 0 : i64
    %w = layout.addr %st, @notify_store::@wake : !llvm.ptr
    cf.br ^loop
  ^loop:
    llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
    %now = llvm.call @monotonic_ns() : () -> i64
    %k = func.call @notify_store_expire(%st, %now) : (!llvm.ptr, i64) -> i64
    %fl = func.call @lock(%st) : (!llvm.ptr) -> i64
    %dl = func.call @earliest(%st) : (!llvm.ptr) -> i64
    layout.store %dl, %st, @notify_store::@armed : i64, !llvm.ptr
    func.call @unlock(%st, %fl) : (!llvm.ptr, i64) -> ()
    %none = arith.cmpi eq, %dl, %c0 : i64
    cf.cond_br %none, ^idle, ^timed
  ^idle:
    %v = work.wait %w
    cf.br ^loop
  ^timed:
    %tv, %to = work.await %w until %dl
    cf.br ^loop
  }

  // Bus listener slots: word 1 the count, then fn[k] at 2 + k, ctx[k] at
  // 2 + NOTIFY_BUS_LISTENERS + k.
  func.func private @bus_word(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @bus : !llvm.ptr
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  func.func private @bus_dispatch(%ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %max = layout.constant @NOTIFY_BUS_LISTENERS
    %np = func.call @bus_word(%c1) : (i64) -> !llvm.ptr
    %n = llvm.load %np atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    scf.for %k = %c0 to %n step %c1 : i64 {
      %fi = arith.addi %k, %c2 : i64
      %ci = arith.addi %fi, %max : i64
      %fp = func.call @bus_word(%fi) : (i64) -> !llvm.ptr
      %cp = func.call @bus_word(%ci) : (i64) -> !llvm.ptr
      %f = llvm.load %fp : !llvm.ptr -> !llvm.ptr
      %x = llvm.load %cp : !llvm.ptr -> !llvm.ptr
      llvm.call %f(%x, %ev) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  func.func @notify_bus_listen(%fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enospc = arith.constant -28 : i64
    %max = layout.constant @NOTIFY_BUS_LISTENERS
    %lk = func.call @bus_word(%c0) : (i64) -> !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %np = func.call @bus_word(%c1) : (i64) -> !llvm.ptr
    %n = llvm.load %np : !llvm.ptr -> i64
    %full = arith.cmpi sge, %n, %max : i64
    %r = scf.if %full -> (i64) {
      scf.yield %enospc : i64
    } else {
      %fi = arith.addi %n, %c2 : i64
      %ci = arith.addi %fi, %max : i64
      %fp = func.call @bus_word(%fi) : (i64) -> !llvm.ptr
      %cp = func.call @bus_word(%ci) : (i64) -> !llvm.ptr
      llvm.store %fn, %fp : !llvm.ptr, !llvm.ptr
      llvm.store %ctx, %cp : !llvm.ptr, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      llvm.store %n1, %np atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      scf.yield %c0 : i64
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  // Bus subscriber: maps every event until the bus fails it.
  func.func private @reader(%sub: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %nl = arith.constant 10 : i8
    %st = llvm.mlir.addressof @svc : !llvm.ptr
    %sz = layout.size @evbus_event
    %ev = llvm.alloca %sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    cf.br ^loop
  ^loop:
    %lost = llvm.call @evbus_next(%sub, %ev, %m1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi sge, %lost, %c0 : i64
    cf.cond_br %ok, ^map, ^fail
  ^map:
    %t = layout.load %ev, @evbus_event::@time : !llvm.ptr -> i64
    %r = func.call @notify_store_event(%st, %ev, %lost, %t) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    func.call @bus_dispatch(%ev) : (!llvm.ptr) -> ()
    cf.br ^loop
  ^fail:
    %m = llvm.mlir.addressof @s_read_fail : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %e = arith.subi %c0, %lost : i64
    llvm.call @putu64(%e) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    llvm.call @evbus_unsubscribe(%sub) : (!llvm.ptr) -> ()
    %g = llvm.mlir.addressof @started : !llvm.ptr
    %rp = llvm.getelementptr %g[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %rp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return %lost : i64
  }

  func.func @notify_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %ebusy = arith.constant -16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = llvm.mlir.addressof @svc : !llvm.ptr
    %g = llvm.mlir.addressof @started : !llvm.ptr
    %rp = llvm.getelementptr %g[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %ex = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %rd = llvm.load %rp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %exon = arith.cmpi ne, %ex, %c0 : i64
    %rdon = arith.cmpi ne, %rd, %c0 : i64
    %both = arith.andi %exon, %rdon : i1
    cf.cond_br %both, ^ret(%ebusy : i64), ^expiry
  ^expiry:
    cf.cond_br %exon, ^sub, ^start_expiry
  ^start_expiry:
    %ok = work.start @expiry(%st) interactive
    cf.cond_br %ok, ^expiry_on, ^ret(%enomem : i64)
  ^expiry_on:
    llvm.store %c1, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    cf.br ^sub
  ^sub:
    %sub = llvm.call @evbus_subscribe() : () -> !llvm.ptr
    %nosub = llvm.icmp "eq" %sub, %null : !llvm.ptr
    cf.cond_br %nosub, ^ret(%enomem : i64), ^spawn
  ^spawn:
    %task = work.spawn @reader(%sub) interactive
    %notask = llvm.icmp "eq" %task, %null : !llvm.ptr
    cf.cond_br %notask, ^unsub, ^run
  ^unsub:
    llvm.call @evbus_unsubscribe(%sub) : (!llvm.ptr) -> ()
    cf.br ^ret(%enomem : i64)
  ^run:
    // The subscriber runs until poweroff: nobody joins it.
    llvm.store %c1, %rp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.call @sched_detach(%task) : (!llvm.ptr) -> ()
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @notify_post(%urg: i64, %t: !llvm.ptr, %tlen: i64, %b: !llvm.ptr, %blen: i64, %ms: i64) -> i64 {
    %st = llvm.mlir.addressof @svc : !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    %r = func.call @notify_store_post(%st, %now, %urg, %t, %tlen, %b, %blen, %ms) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }



  func.func @notify_dismiss(%id: i64) -> i64 {
    %st = llvm.mlir.addressof @svc : !llvm.ptr
    %r = func.call @notify_store_dismiss(%st, %id) : (!llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @notify_listen(%fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %st = llvm.mlir.addressof @svc : !llvm.ptr
    %r = func.call @notify_store_listen(%st, %fn, %ctx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @notify_snapshot(%out: !llvm.ptr, %max: i64) -> i64 {
    %st = llvm.mlir.addressof @svc : !llvm.ptr
    %r = func.call @notify_store_snapshot(%st, %out, %max) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }


}
