// Notifications (desktop/notify.mlir) on private stores with explicit
// times: posting with the urgency's expiry (normal 5 s, critical sticky,
// timeout 0 sticky, explicit timeouts), argument errors, dismiss, listener events in order, expiry and the
// earliest deadline, eviction of the oldest of the lowest urgency when
// full, titles cut at a UTF-8 boundary; the event bus mapping (texts,
// urgencies, sources, silent kinds, the network's first lease and
// renewals silent, coalescing of devices, network and store errors into
// one notification, a new one after expiry, lost-event counting) and the
// GCRA rate limit of shell notices (burst, merge into the newest notice,
// drop when none is held, refill).
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @notify_store_post(!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @notify_store_dismiss(!llvm.ptr, i64) -> i64
  llvm.func @notify_store_listen(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @notify_store_snapshot(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @notify_store_event(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @notify_store_expire(!llvm.ptr, i64) -> i64
  llvm.func @notify_store_deadline(!llvm.ptr) -> i64
  llvm.func @notify_store_stats(!llvm.ptr, !llvm.ptr)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  llvm.mlir.global internal constant @s_hello("Hello\00")
  llvm.mlir.global internal constant @s_world("World\00")
  llvm.mlir.global internal constant @s_hi("Hi\00")
  llvm.mlir.global internal constant @s_there("There\00")
  llvm.mlir.global internal constant @s_empty("\00")
  llvm.mlir.global internal constant @s_net("net\00")
  llvm.mlir.global internal constant @s_blk("blk\00")
  llvm.mlir.global internal constant @s_dev1("Device added\00")
  llvm.mlir.global internal constant @s_dev2("2 devices added\00")
  llvm.mlir.global internal constant @s_devb1("virtio-net at 00:03.0\00")
  llvm.mlir.global internal constant @s_devb2("virtio-net at 00:03.0, virtio-blk at 00:04.0\00")
  llvm.mlir.global internal constant @s_disp("Display 1920\C3\971080\00")
  llvm.mlir.global internal constant @s_netoff("Network disconnected\00")
  llvm.mlir.global internal constant @s_linkdown("Link down\00")
  llvm.mlir.global internal constant @s_linkup("Network link up\00")
  llvm.mlir.global internal constant @s_waiting("Waiting for an address\00")
  llvm.mlir.global internal constant @s_neton("Network connected\00")
  llvm.mlir.global internal constant @s_addr("10.0.2.15\00")
  llvm.mlir.global internal constant @s_err1("Store read error\00")
  llvm.mlir.global internal constant @s_err1b("Block 1234: no intact copy\00")
  llvm.mlir.global internal constant @s_err2("2 store read errors\00")
  llvm.mlir.global internal constant @s_err2b("Block 99: I/O error\00")
  llvm.mlir.global internal constant @s_dmg("Damaged store copy\00")
  llvm.mlir.global internal constant @s_dmgb("Block 7\00")
  llvm.mlir.global internal constant @s_notice("HelloWorld body\00")
  llvm.mlir.global internal constant @s_worldbody("World body\00")
  llvm.mlir.global internal constant @s_n1("N1\00")
  llvm.mlir.global internal constant @s_n5("N5\00")

  // Records listener events: ctx = {count, (what, id) ...}, at most 32
  // (520 bytes).
  func.func private @listener(%ctx: !llvm.ptr, %what: i64, %id: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %n = llvm.load %ctx : !llvm.ptr -> i64
    %room = arith.cmpi slt, %n, %c32 : i64
    scf.if %room {
      %o0 = arith.muli %n, %c2 : i64
      %o = arith.addi %o0, %c1 : i64
      %o1 = arith.addi %o, %c1 : i64
      %pw = llvm.getelementptr %ctx[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pi = llvm.getelementptr %ctx[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %what, %pw : i64, !llvm.ptr
      llvm.store %id, %pi : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      llvm.store %n1, %ctx : i64, !llvm.ptr
    }
    return
  }

  // Listener event i == (what, id).
  func.func private @ev_is(%acc: i64, %ctx: !llvm.ptr, %i: i64, %what: i64, %id: i64, %code: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %o0 = arith.muli %i, %c2 : i64
    %o = arith.addi %o0, %c1 : i64
    %o1 = arith.addi %o, %c1 : i64
    %pw = llvm.getelementptr %ctx[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %pi = llvm.getelementptr %ctx[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %w = llvm.load %pw : !llvm.ptr -> i64
    %d = llvm.load %pi : !llvm.ptr -> i64
    %a = func.call @t_expect_eq(%acc, %w, %what, %code) : (i64, i64, i64, i64) -> i64
    %b = func.call @t_expect_eq(%a, %d, %id, %code) : (i64, i64, i64, i64) -> i64
    return %b : i64
  }

  // The snapshot record of id among out's n, or null.
  func.func private @rec_of(%out: !llvm.ptr, %n: i64, %id: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @notification
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%f = %null) -> (!llvm.ptr) : i64 {
      %o = arith.muli %i, %sz : i64
      %p = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rid = layout.load %p, @notification::@id : !llvm.ptr -> i64
      %hit = arith.cmpi eq, %rid, %id : i64
      %v = arith.select %hit, %p, %f : !llvm.ptr
      scf.yield %v : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Snapshot of st into out (16 records): the count.
  func.func private @snap(%st: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %max = layout.constant @NOTIFY_MAX
    %n = llvm.call @notify_store_snapshot(%st, %out, %max) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %n : i64
  }

  // Notification id of the snapshot has title t and body b (C strings).
  func.func private @text_is(%acc: i64, %out: !llvm.ptr, %n: i64, %id: i64, %t: !llvm.ptr, %b: !llvm.ptr, %code: i64) -> i64 {
    %z = arith.constant 0 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %p = func.call @rec_of(%out, %n, %id) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %p, %null : !llvm.ptr
    %ok = scf.if %has -> (i1) {
      %tl = llvm.call @strlen(%t) : (!llvm.ptr) -> i64
      %bl = llvm.call @strlen(%b) : (!llvm.ptr) -> i64
      %rtl = layout.load %p, @notification::@tlen : !llvm.ptr -> i64
      %rbl = layout.load %p, @notification::@blen : !llvm.ptr -> i64
      %rt = layout.addr %p, @notification::@title : !llvm.ptr
      %rb = layout.addr %p, @notification::@body : !llvm.ptr
      %ct = llvm.call @memcmp(%rt, %t, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %cb = llvm.call @memcmp(%rb, %b, %bl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %e1 = arith.cmpi eq, %rtl, %tl : i64
      %e2 = arith.cmpi eq, %rbl, %bl : i64
      %e3 = arith.cmpi eq, %ct, %z : i32
      %e4 = arith.cmpi eq, %cb, %z : i32
      %e12 = arith.andi %e1, %e2 : i1
      %e34 = arith.andi %e3, %e4 : i1
      %e = arith.andi %e12, %e34 : i1
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = func.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }

  // Field f of notification id in the snapshot (-1 when absent):
  // 0 urgency, 1 expires, 2 count, 3 source, 4 time, 5 updated.
  func.func private @field(%out: !llvm.ptr, %n: i64, %id: i64, %f: i64) -> i64 {
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %p = func.call @rec_of(%out, %n, %id) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %p, %null : !llvm.ptr
    %fi = arith.index_cast %f : i64 to index
    %r = scf.if %has -> (i64) {
      %v = scf.index_switch %fi -> i64
      case 0 { %x = layout.load %p, @notification::@urgency : !llvm.ptr -> i64
        scf.yield %x : i64 }
      case 1 { %x = layout.load %p, @notification::@expires : !llvm.ptr -> i64
        scf.yield %x : i64 }
      case 2 { %x = layout.load %p, @notification::@count : !llvm.ptr -> i64
        scf.yield %x : i64 }
      case 3 { %x = layout.load %p, @notification::@source : !llvm.ptr -> i64
        scf.yield %x : i64 }
      case 4 { %x = layout.load %p, @notification::@time : !llvm.ptr -> i64
        scf.yield %x : i64 }
      default { %x = layout.load %p, @notification::@updated : !llvm.ptr -> i64
        scf.yield %x : i64 }
      scf.yield %v : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }

  func.func private @post(%st: !llvm.ptr, %now: i64, %urg: i64, %t: !llvm.ptr, %b: !llvm.ptr, %ms: i64) -> i64 {
    %tl = llvm.call @strlen(%t) : (!llvm.ptr) -> i64
    %bl = llvm.call @strlen(%b) : (!llvm.ptr) -> i64
    %r = llvm.call @notify_store_post(%st, %now, %urg, %t, %tl, %b, %bl, %ms) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  // Maps the event (kind, a, b, text) at now with lost events.
  func.func private @event(%st: !llvm.ptr, %ev: !llvm.ptr, %kind: i64, %a: i64, %b: i64, %text: !llvm.ptr, %lost: i64, %now: i64) -> i64 {
    %sz = layout.size @evbus_event
    %z = arith.constant 0 : i8
    %x = llvm.call @memset(%ev, %z, %sz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %tl = llvm.call @strlen(%text) : (!llvm.ptr) -> i64
    layout.store %kind, %ev, @evbus_event::@kind : i64, !llvm.ptr
    layout.store %a, %ev, @evbus_event::@a : i64, !llvm.ptr
    layout.store %b, %ev, @evbus_event::@b : i64, !llvm.ptr
    layout.store %tl, %ev, @evbus_event::@tlen : i64, !llvm.ptr
    layout.store %now, %ev, @evbus_event::@time : i64, !llvm.ptr
    %tp = layout.addr %ev, @evbus_event::@text : !llvm.ptr
    %y = llvm.call @memcpy(%tp, %text, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r = llvm.call @notify_store_event(%st, %ev, %lost, %now) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  func.func private @new_store() -> !llvm.ptr {
    %sz = layout.size @notify_store
    %st = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    return %st : !llvm.ptr
  }

  func.func private @new_out() -> !llvm.ptr {
    %max = layout.constant @NOTIFY_MAX
    %sz = layout.size @notification
    %b = arith.muli %max, %sz : i64
    %o = llvm.call @alloc_zeroed(%b) : (i64) -> !llvm.ptr
    return %o : !llvm.ptr
  }

  func.func @test_notify_store_semantics() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %m1 = arith.constant -1 : i64
    %cctx = arith.constant 520 : i64
    %ms1500 = arith.constant 1500 : i64
    %ms1000 = arith.constant 1000 : i64
    %t0 = arith.constant 1000 : i64
    %t10 = arith.constant 1010 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %low = layout.constant @NOTICE_LOW
    %normal = layout.constant @NOTICE_NORMAL
    %crit = layout.constant @NOTICE_CRITICAL
    %added = layout.constant @NOTIFY_ADDED
    %changed = layout.constant @NOTIFY_CHANGED
    %removed = layout.constant @NOTIFY_REMOVED
    %st = func.call @new_store() : () -> !llvm.ptr
    %out = func.call @new_out() : () -> !llvm.ptr
    %ctx = llvm.call @alloc_zeroed(%cctx) : (i64) -> !llvm.ptr
    %fn = work.fn_addr @listener
    %l = llvm.call @notify_store_listen(%st, %fn, %ctx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %a0 = func.call @t_expect_eq(%c0, %l, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %hello = llvm.mlir.addressof @s_hello : !llvm.ptr
    %world = llvm.mlir.addressof @s_world : !llvm.ptr
    %hi = llvm.mlir.addressof @s_hi : !llvm.ptr
    %there = llvm.mlir.addressof @s_there : !llvm.ptr
    %empty = llvm.mlir.addressof @s_empty : !llvm.ptr
    %id1 = func.call @post(%st, %t0, %normal, %hello, %world, %m1) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %id2 = func.call @post(%st, %t0, %crit, %hi, %empty, %ms1000) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %id3 = func.call @post(%st, %t0, %low, %hi, %empty, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %id4 = func.call @post(%st, %t0, %normal, %hi, %empty, %ms1500) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %id1, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %id4, %c4, %c3) : (i64, i64, i64, i64) -> i64
    // Errors: urgency 3, a null title with a length, a negative length.
    %b1 = llvm.call @notify_store_post(%st, %t0, %c3, %hi, %c2, %null, %c0, %m1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %b2 = llvm.call @notify_store_post(%st, %t0, %low, %null, %c2, %null, %c0, %m1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %b3 = llvm.call @notify_store_post(%st, %t0, %low, %hi, %m1, %null, %c0, %m1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %b1, %einval, %c4) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %b2, %einval, %c5) : (i64, i64, i64, i64) -> i64
    %k6 = arith.constant 6 : i64
    %a5 = func.call @t_expect_eq(%a4, %b3, %einval, %k6) : (i64, i64, i64, i64) -> i64
    // Expiries: normal 5 s, critical sticky despite its timeout, timeout
    // 0 sticky, 1500 ms.
    %n = func.call @snap(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %k7 = arith.constant 7 : i64
    %a6 = func.call @t_expect_eq(%a5, %n, %c4, %k7) : (i64, i64, i64, i64) -> i64
    %e1 = func.call @field(%out, %n, %c1, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
    %e2 = func.call @field(%out, %n, %c2, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
    %e3 = func.call @field(%out, %n, %c3, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
    %e4 = func.call @field(%out, %n, %c4, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
    %w1 = arith.constant 5000001000 : i64
    %w4 = arith.constant 1500001000 : i64
    %k8 = arith.constant 8 : i64
    %k9 = arith.constant 9 : i64
    %k10 = arith.constant 10 : i64
    %k11 = arith.constant 11 : i64
    %a7 = func.call @t_expect_eq(%a6, %e1, %w1, %k8) : (i64, i64, i64, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %e2, %c0, %k9) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %e3, %c0, %k10) : (i64, i64, i64, i64) -> i64
    %a10 = func.call @t_expect_eq(%a9, %e4, %w4, %k11) : (i64, i64, i64, i64) -> i64
    %k12 = arith.constant 12 : i64
    %a11 = func.call @text_is(%a10, %out, %n, %c1, %hello, %world, %k12) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    // Dismiss.
    %d1 = llvm.call @notify_store_dismiss(%st, %c3) : (!llvm.ptr, i64) -> i64
    %d2 = llvm.call @notify_store_dismiss(%st, %c3) : (!llvm.ptr, i64) -> i64
    %k18 = arith.constant 18 : i64
    %k19 = arith.constant 19 : i64
    %a17 = func.call @t_expect_eq(%a11, %d1, %c0, %k18) : (i64, i64, i64, i64) -> i64
    %a18 = func.call @t_expect_eq(%a17, %d2, %enoent, %k19) : (i64, i64, i64, i64) -> i64
    // Expiry in deadline order.
    %dl1 = llvm.call @notify_store_deadline(%st) : (!llvm.ptr) -> i64
    %k20 = arith.constant 20 : i64
    %a19 = func.call @t_expect_eq(%a18, %dl1, %w4, %k20) : (i64, i64, i64, i64) -> i64
    %early = arith.constant 1500000999 : i64
    %x0 = llvm.call @notify_store_expire(%st, %early) : (!llvm.ptr, i64) -> i64
    %x1 = llvm.call @notify_store_expire(%st, %w4) : (!llvm.ptr, i64) -> i64
    %late = arith.constant 6000000000 : i64
    %x2 = llvm.call @notify_store_expire(%st, %late) : (!llvm.ptr, i64) -> i64
    %dl2 = llvm.call @notify_store_deadline(%st) : (!llvm.ptr) -> i64
    %k21 = arith.constant 21 : i64
    %k22 = arith.constant 22 : i64
    %k23 = arith.constant 23 : i64
    %k24 = arith.constant 24 : i64
    %a20 = func.call @t_expect_eq(%a19, %x0, %c0, %k21) : (i64, i64, i64, i64) -> i64
    %a21 = func.call @t_expect_eq(%a20, %x1, %c1, %k22) : (i64, i64, i64, i64) -> i64
    %a22 = func.call @t_expect_eq(%a21, %x2, %c1, %k23) : (i64, i64, i64, i64) -> i64
    %a23 = func.call @t_expect_eq(%a22, %dl2, %c0, %k24) : (i64, i64, i64, i64) -> i64
    %n3 = func.call @snap(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %only = func.call @field(%out, %n3, %c2, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %k25 = arith.constant 25 : i64
    %k26 = arith.constant 26 : i64
    %a24 = func.call @t_expect_eq(%a23, %n3, %c1, %k25) : (i64, i64, i64, i64) -> i64
    %a25 = func.call @t_expect_eq(%a24, %only, %crit, %k26) : (i64, i64, i64, i64) -> i64
    // Listener: added 1..4, removed 3, 4, 1.
    %ne = llvm.load %ctx : !llvm.ptr -> i64
    %k27 = arith.constant 27 : i64
    %k28 = arith.constant 28 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %a26 = func.call @t_expect_eq(%a25, %ne, %c7, %k27) : (i64, i64, i64, i64) -> i64
    %v0 = func.call @ev_is(%a26, %ctx, %c0, %added, %c1, %k28) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %v1 = func.call @ev_is(%v0, %ctx, %c3, %added, %c4, %k28) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %v3 = func.call @ev_is(%v1, %ctx, %c4, %removed, %c3, %k28) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %v4 = func.call @ev_is(%v3, %ctx, %c5, %removed, %c4, %k28) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %v5 = func.call @ev_is(%v4, %ctx, %c6, %removed, %c1, %k28) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    llvm.call @free(%ctx) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%st) : (!llvm.ptr) -> ()
    return %v5 : i64
  }

  func.func @test_notify_store_full() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c97 = arith.constant 97 : i64
    %cctx = arith.constant 520 : i64
    %m1 = arith.constant -1 : i64
    %t = arith.constant 1000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %low = layout.constant @NOTICE_LOW
    %normal = layout.constant @NOTICE_NORMAL
    %crit = layout.constant @NOTICE_CRITICAL
    %added = layout.constant @NOTIFY_ADDED
    %removed = layout.constant @NOTIFY_REMOVED
    %hi = llvm.mlir.addressof @s_hi : !llvm.ptr
    %empty = llvm.mlir.addressof @s_empty : !llvm.ptr
    %st = func.call @new_store() : () -> !llvm.ptr
    %out = func.call @new_out() : () -> !llvm.ptr
    %ctx = llvm.call @alloc_zeroed(%cctx) : (i64) -> !llvm.ptr
    %fn = work.fn_addr @listener
    %l = llvm.call @notify_store_listen(%st, %fn, %ctx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    // 1 critical, 2..15 normal, 16 low: full.
    %i1 = func.call @post(%st, %t, %crit, %hi, %empty, %m1) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    scf.for %i = %c2 to %c16 step %c1 : i64 {
      %x = func.call @post(%st, %t, %normal, %hi, %empty, %m1) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    }
    %i16 = func.call @post(%st, %t, %low, %hi, %empty, %m1) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %i16, %c16, %c1) : (i64, i64, i64, i64) -> i64
    // 17 replaces the low one, 18 the oldest normal (2).
    %i17 = func.call @post(%st, %t, %normal, %hi, %empty, %m1) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %i18 = func.call @post(%st, %t, %normal, %hi, %empty, %m1) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %i18, %c18, %c2) : (i64, i64, i64, i64) -> i64
    %ne = llvm.load %ctx : !llvm.ptr -> i64
    %c20 = arith.constant 20 : i64
    %a3 = func.call @t_expect_eq(%a2, %ne, %c20, %c3) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @ev_is(%a3, %ctx, %c16, %removed, %c16, %c4) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %a5 = func.call @ev_is(%a4, %ctx, %c17, %added, %c17, %c4) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %c19 = arith.constant 19 : i64
    %a6 = func.call @ev_is(%a5, %ctx, %c18, %removed, %c2, %c4) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %n = func.call @snap(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %c5 = arith.constant 5 : i64
    %a7 = func.call @t_expect_eq(%a6, %n, %c16, %c5) : (i64, i64, i64, i64) -> i64
    %sz = layout.size @notification
    %o1 = llvm.getelementptr %out[%sz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %f0 = layout.load %out, @notification::@id : !llvm.ptr -> i64
    %f1 = layout.load %o1, @notification::@id : !llvm.ptr -> i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %a8 = func.call @t_expect_eq(%a7, %f0, %c1, %c6) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %f1, %c3, %c7) : (i64, i64, i64, i64) -> i64
    // A title of 95 'a' and an e-acute (bytes 95, 96) is cut before it.
    %buf = llvm.call @alloc_zeroed(%c97) : (i64) -> !llvm.ptr
    %ca = arith.constant 97 : i8
    %x0 = llvm.call @memset(%buf, %ca, %c97) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %c95 = arith.constant 95 : i64
    %c96 = arith.constant 96 : i64
    %p95 = llvm.getelementptr %buf[%c95] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %p96 = llvm.getelementptr %buf[%c96] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b0 = arith.constant -61 : i8
    %b1 = arith.constant -87 : i8
    llvm.store %b0, %p95 : i8, !llvm.ptr
    llvm.store %b1, %p96 : i8, !llvm.ptr
    %id = llvm.call @notify_store_post(%st, %t, %normal, %buf, %c97, %null, %c0, %m1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %n2 = func.call @snap(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %p = func.call @rec_of(%out, %n2, %id) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %tl = layout.load %p, @notification::@tlen : !llvm.ptr -> i64
    %c8 = arith.constant 8 : i64
    %a10 = func.call @t_expect_eq(%a9, %tl, %c95, %c8) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%ctx) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%st) : (!llvm.ptr) -> ()
    return %a10 : i64
  }

  func.func @test_notify_event_map() -> i64 attributes {test.pure} {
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
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %now = arith.constant 1000000000 : i64
    %low = layout.constant @NOTICE_LOW
    %normal = layout.constant @NOTICE_NORMAL
    %crit = layout.constant @NOTICE_CRITICAL
    %sdev = layout.constant @NOTIFY_SRC_DEVICES
    %kadd = layout.constant @EV_DEVICE_ADDED
    %kres = layout.constant @EV_DISPLAY_RESIZED
    %kup = layout.constant @EV_LINK_UP
    %kdown = layout.constant @EV_LINK_DOWN
    %klease = layout.constant @EV_DHCP_LEASE
    %kerr = layout.constant @EV_STORE_ERROR
    %kdmg = layout.constant @EV_STORE_DEGRADED
    %kvol = layout.constant @EV_VOLUME
    %khp = layout.constant @EV_HOTPLUG
    %kntp = layout.constant @EV_NTP_SYNC
    %kaud = layout.constant @EV_AUDIO_ADDED
    %knot = layout.constant @EV_NOTICE
    %e = llvm.mlir.addressof @s_empty : !llvm.ptr
    %snet = llvm.mlir.addressof @s_net : !llvm.ptr
    %sblk = llvm.mlir.addressof @s_blk : !llvm.ptr
    %st = func.call @new_store() : () -> !llvm.ptr
    %out = func.call @new_out() : () -> !llvm.ptr
    %esz = layout.size @evbus_event
    %ev = llvm.call @alloc_zeroed(%esz) : (i64) -> !llvm.ptr
    // Devices: one, then a second merged.
    %bdf3 = arith.constant 24 : i64
    %bdf4 = arith.constant 32 : i64
    %r1 = func.call @event(%st, %ev, %kadd, %c1, %bdf3, %snet, %c0, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %n1 = func.call @snap(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %t1 = llvm.mlir.addressof @s_dev1 : !llvm.ptr
    %b1 = llvm.mlir.addressof @s_devb1 : !llvm.ptr
    %a1 = func.call @t_expect_eq(%c0, %r1, %c1, %c1) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @text_is(%a1, %out, %n1, %c1, %t1, %b1, %c2) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %src = func.call @field(%out, %n1, %c1, %c3) : (!llvm.ptr, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %src, %sdev, %c3) : (i64, i64, i64, i64) -> i64
    %later = arith.constant 1100000000 : i64
    %r2 = func.call @event(%st, %ev, %kadd, %c2, %bdf4, %sblk, %c0, %later) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %n2 = func.call @snap(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %t2 = llvm.mlir.addressof @s_dev2 : !llvm.ptr
    %b2 = llvm.mlir.addressof @s_devb2 : !llvm.ptr
    %a4 = func.call @t_expect_eq(%a3, %r2, %c1, %c4) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @text_is(%a4, %out, %n2, %c1, %t2, %b2, %c5) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %cnt = func.call @field(%out, %n2, %c1, %c2) : (!llvm.ptr, i64, i64, i64) -> i64
    %exp = func.call @field(%out, %n2, %c1, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
    %wexp = arith.constant 6100000000 : i64
    %a6 = func.call @t_expect_eq(%a5, %cnt, %c2, %c6) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %exp, %wexp, %c7) : (i64, i64, i64, i64) -> i64
    // Display, low.
    %w = arith.constant 1920 : i64
    %h = arith.constant 1080 : i64
    %r3 = func.call @event(%st, %ev, %kres, %w, %h, %e, %c0, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %n3 = func.call @snap(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %tdisp = llvm.mlir.addressof @s_disp : !llvm.ptr
    %a8 = func.call @t_expect_eq(%a7, %r3, %c2, %c8) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @text_is(%a8, %out, %n3, %c2, %tdisp, %e, %c9) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %u3 = func.call @field(%out, %n3, %c2, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %k10 = arith.constant 10 : i64
    %a10 = func.call @t_expect_eq(%a9, %u3, %low, %k10) : (i64, i64, i64, i64) -> i64
    // Network: the first link and lease are silent; a loss is told, the
    // link and lease after it update the same notification; a renewal is
    // silent.
    %ip = arith.constant 167772687 : i64
    %secs = arith.constant 86400 : i64
    %s1 = func.call @event(%st, %ev, %kup, %c1, %c0, %e, %c0, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %s2 = func.call @event(%st, %ev, %klease, %ip, %secs, %e, %c0, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k11 = arith.constant 11 : i64
    %a11 = func.call @t_expect_eq(%a10, %s1, %c0, %k11) : (i64, i64, i64, i64) -> i64
    %a12 = func.call @t_expect_eq(%a11, %s2, %c0, %k11) : (i64, i64, i64, i64) -> i64
    %r4 = func.call @event(%st, %ev, %kdown, %c0, %c0, %e, %c0, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %n4 = func.call @snap(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %toff = llvm.mlir.addressof @s_netoff : !llvm.ptr
    %bdown = llvm.mlir.addressof @s_linkdown : !llvm.ptr
    %k12 = arith.constant 12 : i64
    %a13 = func.call @t_expect_eq(%a12, %r4, %c3, %k12) : (i64, i64, i64, i64) -> i64
    %a14 = func.call @text_is(%a13, %out, %n4, %c3, %toff, %bdown, %k12) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %r5 = func.call @event(%st, %ev, %kup, %c1, %c0, %e, %c0, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %n5 = func.call @snap(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %tup = llvm.mlir.addressof @s_linkup : !llvm.ptr
    %bwait = llvm.mlir.addressof @s_waiting : !llvm.ptr
    %k13 = arith.constant 13 : i64
    %a15 = func.call @t_expect_eq(%a14, %r5, %c3, %k13) : (i64, i64, i64, i64) -> i64
    %a16 = func.call @text_is(%a15, %out, %n5, %c3, %tup, %bwait, %k13) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %r6 = func.call @event(%st, %ev, %klease, %ip, %secs, %e, %c0, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %n6 = func.call @snap(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %ton = llvm.mlir.addressof @s_neton : !llvm.ptr
    %baddr = llvm.mlir.addressof @s_addr : !llvm.ptr
    %k14 = arith.constant 14 : i64
    %a17 = func.call @t_expect_eq(%a16, %r6, %c3, %k14) : (i64, i64, i64, i64) -> i64
    %a18 = func.call @text_is(%a17, %out, %n6, %c3, %ton, %baddr, %k14) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %s3 = func.call @event(%st, %ev, %klease, %ip, %secs, %e, %c0, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k15 = arith.constant 15 : i64
    %a19 = func.call @t_expect_eq(%a18, %s3, %c0, %k15) : (i64, i64, i64, i64) -> i64
    // Store errors: critical, sticky, counted; damage normal.
    %lba = arith.constant 1234 : i64
    %ebad = arith.constant -74 : i64
    %r7 = func.call @event(%st, %ev, %kerr, %lba, %ebad, %e, %c0, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %lba2 = arith.constant 99 : i64
    %eio = arith.constant -5 : i64
    %n7 = func.call @snap(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %terr1 = llvm.mlir.addressof @s_err1 : !llvm.ptr
    %berr1 = llvm.mlir.addressof @s_err1b : !llvm.ptr
    %k16 = arith.constant 16 : i64
    %a20 = func.call @t_expect_eq(%a19, %r7, %c4, %k16) : (i64, i64, i64, i64) -> i64
    %a21 = func.call @text_is(%a20, %out, %n7, %c4, %terr1, %berr1, %k16) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %r8 = func.call @event(%st, %ev, %kerr, %lba2, %eio, %e, %c0, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %n8 = func.call @snap(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %terr2 = llvm.mlir.addressof @s_err2 : !llvm.ptr
    %berr2 = llvm.mlir.addressof @s_err2b : !llvm.ptr
    %k17 = arith.constant 17 : i64
    %a22 = func.call @t_expect_eq(%a21, %r8, %c4, %k17) : (i64, i64, i64, i64) -> i64
    %a23 = func.call @text_is(%a22, %out, %n8, %c4, %terr2, %berr2, %k17) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %u8 = func.call @field(%out, %n8, %c4, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %x8 = func.call @field(%out, %n8, %c4, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
    %k18 = arith.constant 18 : i64
    %a24 = func.call @t_expect_eq(%a23, %u8, %crit, %k18) : (i64, i64, i64, i64) -> i64
    %a25 = func.call @t_expect_eq(%a24, %x8, %c0, %k18) : (i64, i64, i64, i64) -> i64
    %r9 = func.call @event(%st, %ev, %kdmg, %c7, %c0, %e, %c0, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %n9 = func.call @snap(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %tdmg = llvm.mlir.addressof @s_dmg : !llvm.ptr
    %bdmg = llvm.mlir.addressof @s_dmgb : !llvm.ptr
    %k19 = arith.constant 19 : i64
    %a26 = func.call @t_expect_eq(%a25, %r9, %c5, %k19) : (i64, i64, i64, i64) -> i64
    %a27 = func.call @text_is(%a26, %out, %n9, %c5, %tdmg, %bdmg, %k19) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    // Silent kinds; three lost events reported with one.
    %q1 = func.call @event(%st, %ev, %kvol, %c5, %c0, %e, %c3, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %q2 = func.call @event(%st, %ev, %khp, %c5, %c1, %e, %c0, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %q3 = func.call @event(%st, %ev, %kntp, %c5, %c1, %e, %c0, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %q4 = func.call @event(%st, %ev, %kaud, %c5, %c0, %e, %c0, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    // Kinds the mapping does not know (EV_IP6_ADDR = 17, one added later)
    // stay silent, even with a text that would make a notice.
    %kip6 = arith.constant 17 : i64
    %knew = arith.constant 1000 : i64
    %shi = llvm.mlir.addressof @s_hi : !llvm.ptr
    %q5 = func.call @event(%st, %ev, %kip6, %c5, %c1, %shi, %c0, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %q6 = func.call @event(%st, %ev, %knew, %c5, %c1, %shi, %c0, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %q12 = arith.ori %q1, %q2 : i64
    %q34 = arith.ori %q3, %q4 : i64
    %q56 = arith.ori %q5, %q6 : i64
    %q0 = arith.ori %q12, %q34 : i64
    %q = arith.ori %q0, %q56 : i64
    %k20 = arith.constant 20 : i64
    %a28 = func.call @t_expect_eq(%a27, %q, %c0, %k20) : (i64, i64, i64, i64) -> i64
    // Notices: title and body split at b; a bad urgency is normal.
    %snot = llvm.mlir.addressof @s_notice : !llvm.ptr
    %r10 = func.call @event(%st, %ev, %knot, %crit, %c5, %snot, %c0, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %hi = llvm.mlir.addressof @s_hi : !llvm.ptr
    %r11 = func.call @event(%st, %ev, %knot, %c9, %c2, %hi, %c0, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %n10 = func.call @snap(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %thello = llvm.mlir.addressof @s_hello : !llvm.ptr
    %bwb = llvm.mlir.addressof @s_worldbody : !llvm.ptr
    %k21 = arith.constant 21 : i64
    %k22 = arith.constant 22 : i64
    %a29 = func.call @t_expect_eq(%a28, %r10, %c6, %k21) : (i64, i64, i64, i64) -> i64
    %a30 = func.call @text_is(%a29, %out, %n10, %c6, %thello, %bwb, %k21) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %a31 = func.call @text_is(%a30, %out, %n10, %c7, %hi, %e, %k22) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %u10 = func.call @field(%out, %n10, %c6, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %u11 = func.call @field(%out, %n10, %c7, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %a32 = func.call @t_expect_eq(%a31, %u10, %crit, %k22) : (i64, i64, i64, i64) -> i64
    %a33 = func.call @t_expect_eq(%a32, %u11, %normal, %k22) : (i64, i64, i64, i64) -> i64
    // Expiry leaves the two critical ones; the device group starts over.
    %t6 = arith.constant 7000000000 : i64
    %x = llvm.call @notify_store_expire(%st, %t6) : (!llvm.ptr, i64) -> i64
    %k23 = arith.constant 23 : i64
    %a34 = func.call @t_expect_eq(%a33, %x, %c5, %k23) : (i64, i64, i64, i64) -> i64
    %r12 = func.call @event(%st, %ev, %kadd, %c1, %bdf3, %snet, %c0, %t6) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %n12 = func.call @snap(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %k24 = arith.constant 24 : i64
    %a35 = func.call @t_expect_eq(%a34, %r12, %c8, %k24) : (i64, i64, i64, i64) -> i64
    %a36 = func.call @text_is(%a35, %out, %n12, %c8, %t1, %b1, %k24) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %stats = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    llvm.call @notify_store_stats(%st, %stats) : (!llvm.ptr, !llvm.ptr) -> ()
    %pl = llvm.getelementptr %stats[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %lost = llvm.load %pl : !llvm.ptr -> i64
    %posted = llvm.load %stats : !llvm.ptr -> i64
    %k25 = arith.constant 25 : i64
    %a37 = func.call @t_expect_eq(%a36, %lost, %c3, %k25) : (i64, i64, i64, i64) -> i64
    %a38 = func.call @t_expect_eq(%a37, %posted, %c8, %k25) : (i64, i64, i64, i64) -> i64
    %rn = llvm.call @notify_store_event(%st, %null, %c0, %now) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %k26 = arith.constant 26 : i64
    %a39 = func.call @t_expect_eq(%a38, %rn, %einval, %k26) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%ev) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%st) : (!llvm.ptr) -> ()
    return %a39 : i64
  }

  func.func @test_notify_event_ratelimit() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %t = arith.constant 1000000000 : i64
    %t1 = arith.constant 2000000000 : i64
    %normal = layout.constant @NOTICE_NORMAL
    %knot = layout.constant @EV_NOTICE
    %n1 = llvm.mlir.addressof @s_n1 : !llvm.ptr
    %n5 = llvm.mlir.addressof @s_n5 : !llvm.ptr
    %e = llvm.mlir.addressof @s_empty : !llvm.ptr
    %st = func.call @new_store() : () -> !llvm.ptr
    %out = func.call @new_out() : () -> !llvm.ptr
    %esz = layout.size @evbus_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // A burst of four is four notifications.
    %last = scf.for %i = %c0 to %c4 step %c1 iter_args(%r = %c0) -> (i64) : i64 {
      %x = func.call @event(%st, %ev, %knot, %normal, %c2, %n1, %c0, %t) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    %a1 = func.call @t_expect_eq(%c0, %last, %c4, %c1) : (i64, i64, i64, i64) -> i64
    // The fifth replaces the newest (4), counted.
    %r5 = func.call @event(%st, %ev, %knot, %normal, %c2, %n5, %c0, %t) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %r5, %c4, %c2) : (i64, i64, i64, i64) -> i64
    %n = func.call @snap(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %a3 = func.call @text_is(%a2, %out, %n, %c4, %n5, %e, %c3) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %cnt = func.call @field(%out, %n, %c4, %c2) : (!llvm.ptr, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %cnt, %c2, %c4) : (i64, i64, i64, i64) -> i64
    // With it dismissed, the sixth is dropped and counted.
    %d = llvm.call @notify_store_dismiss(%st, %c4) : (!llvm.ptr, i64) -> i64
    %r6 = func.call @event(%st, %ev, %knot, %normal, %c2, %n1, %c0, %t) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %r6, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %stats = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    llvm.call @notify_store_stats(%st, %stats) : (!llvm.ptr, !llvm.ptr) -> ()
    %pd = llvm.getelementptr %stats[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %dropped = llvm.load %pd : !llvm.ptr -> i64
    %a6 = func.call @t_expect_eq(%a5, %dropped, %c1, %c6) : (i64, i64, i64, i64) -> i64
    // One interval later one more conforms; the next is merged into it.
    %r7 = func.call @event(%st, %ev, %knot, %normal, %c2, %n1, %c0, %t1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %r8 = func.call @event(%st, %ev, %knot, %normal, %c2, %n1, %c0, %t1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %r7, %c5, %c7) : (i64, i64, i64, i64) -> i64
    %k8 = arith.constant 8 : i64
    %a8 = func.call @t_expect_eq(%a7, %r8, %c5, %k8) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%st) : (!llvm.ptr) -> ()
    return %a8 : i64
  }
}
