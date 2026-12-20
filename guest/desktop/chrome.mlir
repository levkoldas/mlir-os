// The desktop chrome's task: one interactive task draws and commits the
// scenes of the top bar (desktop/bar.mlir), the dock (desktop/dock.mlir),
// the notification cards (desktop/cards.mlir) and the OSD
// (desktop/osd.mlir).  Everything that tells the chrome about a change
// runs elsewhere and must not block or draw: the hub's listeners,
// bindings and region callbacks (the hub task), the sysstat sampler and
// the notification store's listeners (their tasks and continuations), the
// compositor's animation completions (its loop).  They record what
// changed in their component's state and kick its client; the task does
// the work.  This is the event-loop shape of a Wayland shell client (one
// thread owning the surfaces, woken by its file descriptors and timers:
// waybar, swaync), with the components' timers merged into one deadline.
//
// Loop: reset the wait object, then for every client whose kick is
// pending (an atomic exchange clears it) or whose deadline has passed,
// call fn(ctx, now) -> its next deadline (monotonic ns, 0: none).  Then
// sleep on the wait object until the earliest deadline (one exact timer,
// sched/timer.mlir, armed only when some client has a deadline) or
// without a timeout.  A kick after the reset wakes the sleep, so none is
// lost.  An idle chrome holds no timer and runs nothing (Still Water);
// the clock's minute, the OSD's hold and the dock's tooltip delay are the
// only deadlines, and only while they matter.
//
// API:
//   chrome_start() -> 0 | -EBUSY (started) | -ENOMEM | the first
//       component start error (bar_start, dock_start, cards_start,
//       osd_start; the others still start): kmain, after desktop_boot;
//       returns after the task's first round, so the chrome is drawn when
//       desktop_ready asks for the "desktop" report.  Blocks the caller
//       (a task)
//   chrome_client(fn, ctx) -> slot | -ENOSPC (CHROME_CLIENTS) | -ENODEV
//       (not started): fn(ctx, now) -> next deadline, in the chrome task;
//       its first call follows at once
//   chrome_kick(slot)    any context: fn runs soon
//   chrome_style(out, radius, material, shadow): a @comp_style with the
//       logical radius times the display scale, no border
//   chrome_time(buf, cap, pattern, unix_s) -> n | -EINVAL | -ENOSPC: the
//       local time (settings_tz's zone, UTC when it has none) formatted by
//       time_fmt
//   chrome_measure(face, px, str, len) -> advance width in pixels |
//       text_measure's error
// Costs: a loop round O(CHROME_CLIENTS) plus the work functions;
// chrome_kick O(1) (an exchange and a wake).
// State: @chrome (guest/layout/chrome.mlir), allocated by chrome_start.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @monotonic_ns() -> i64
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  llvm.func @sched_detach(!llvm.ptr)
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @compositor_scale() -> i64
  llvm.func @settings_tz(!llvm.ptr) -> i64
  llvm.func @tz_local(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @time_fmt(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @text_measure(i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @bar_start() -> i64
  llvm.func @dock_start() -> i64
  llvm.func @cards_start() -> i64
  llvm.func @osd_start() -> i64

  llvm.mlir.global internal @state(0 : i64) {alignment = 8 : i64} : i64

  func.func private @st() -> !llvm.ptr {
    %g = llvm.mlir.addressof @state : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %p = llvm.inttoptr %v : i64 to !llvm.ptr
    return %p : !llvm.ptr
  }

  // Timer callback (interrupt context): wakes the loop.
  func.func private @fire(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    work.wake %w, %c0
    return
  }

  func.func private @loop(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %big = arith.constant 9223372036854775807 : i64
    %w = layout.addr %st, @chrome::@wake : !llvm.ptr
    %t = layout.addr %st, @chrome::@timer : !llvm.ptr
    %ff = work.fn_addr @fire
    llvm.call @timer_init(%t, %ff, %w) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    // The first round waits until chrome_start registered the components.
    %go = layout.addr %st, @chrome::@go : !llvm.ptr
    %g0 = work.wait %go
    cf.br ^top
  ^top:
    llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
    %now = llvm.call @monotonic_ns() : () -> i64
    %np = layout.addr %st, @chrome::@n : !llvm.ptr
    %n = llvm.load %np atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %min = scf.for %i = %c0 to %n step %c1 iter_args(%m = %big) -> (i64) : i64 {
      %pp = layout.addr %st, @chrome::@pending[%i] : !llvm.ptr
      %p = llvm.atomicrmw xchg %pp, %c0 acq_rel : !llvm.ptr, i64
      %dl = layout.load %st, @chrome::@deadline[%i] : !llvm.ptr -> i64
      %kicked = arith.cmpi ne, %p, %c0 : i64
      %has = arith.cmpi sgt, %dl, %c0 : i64
      %past = arith.cmpi sle, %dl, %now : i64
      %due = arith.andi %has, %past : i1
      %run = arith.ori %kicked, %due : i1
      %nd = scf.if %run -> (i64) {
        %f = layout.load %st, @chrome::@fn[%i] : !llvm.ptr -> !llvm.ptr
        %x = layout.load %st, @chrome::@ctx[%i] : !llvm.ptr -> !llvm.ptr
        %d = llvm.call %f(%x, %now) : !llvm.ptr, (!llvm.ptr, i64) -> i64
        layout.store %d, %st, @chrome::@deadline[%i] : i64, !llvm.ptr
        scf.yield %d : i64
      } else {
        scf.yield %dl : i64
      }
      %some = arith.cmpi sgt, %nd, %c0 : i64
      %lt = arith.cmpi slt, %nd, %m : i64
      %take = arith.andi %some, %lt : i1
      %m1 = arith.select %take, %nd, %m : i64
      scf.yield %m1 : i64
    }
    %ready = layout.addr %st, @chrome::@ready : !llvm.ptr
    work.wake %ready, %c0
    %none = arith.cmpi eq, %min, %big : i64
    cf.cond_br %none, ^idle, ^timed
  ^idle:
    %v = work.wait %w
    cf.br ^top
  ^timed:
    %armed = llvm.call @timer_add(%t, %min) : (!llvm.ptr, i64) -> i1
    cf.cond_br %armed, ^sleep, ^poll
  ^sleep:
    %v2 = work.wait %w
    %x = llvm.call @timer_cancel(%t) : (!llvm.ptr) -> i1
    cf.br ^top
  ^poll:
    // No timer (the heap could not grow): wait out the deadline without
    // running rounds (sleep_ns yields until it passes), then look again.
    %left = arith.subi %min, %now : i64
    %sl = llvm.call @sleep_ns(%left) : (i64) -> i1
    cf.br ^top
  }

  func.func @chrome_client(%fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %enospc = arith.constant -28 : i64
    %max = layout.constant @CHROME_CLIENTS
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @st() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      %lk = layout.addr %st, @chrome::@lock : !llvm.ptr
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %np = layout.addr %st, @chrome::@n : !llvm.ptr
      %n = llvm.load %np : !llvm.ptr -> i64
      %full = arith.cmpi sge, %n, %max : i64
      %v = scf.if %full -> (i64) {
        scf.yield %enospc : i64
      } else {
        layout.store %fn, %st, @chrome::@fn[%n] : !llvm.ptr, !llvm.ptr
        layout.store %ctx, %st, @chrome::@ctx[%n] : !llvm.ptr, !llvm.ptr
        layout.store %c1, %st, @chrome::@pending[%n] : i64, !llvm.ptr
        %n1 = arith.addi %n, %c1 : i64
        llvm.store %n1, %np atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        scf.yield %n : i64
      }
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      %w = layout.addr %st, @chrome::@wake : !llvm.ptr
      %c0 = arith.constant 0 : i64
      work.wake %w, %c0
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @chrome_kick(%slot: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @st() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %st, %null : !llvm.ptr
    %valid = arith.cmpi sge, %slot, %c0 : i64
    %go = arith.andi %has, %valid : i1
    scf.if %go {
      %pp = layout.addr %st, @chrome::@pending[%slot] : !llvm.ptr
      llvm.store %c1, %pp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %w = layout.addr %st, @chrome::@wake : !llvm.ptr
      work.wake %w, %c0
    }
    return
  }

  func.func @chrome_style(%out: !llvm.ptr, %radius: i64, %material: i64, %shadow: i64) {
    %c0 = arith.constant 0 : i64
    %role = layout.constant @TH_CONTROL
    %s = llvm.call @compositor_scale() : () -> i64
    %r = arith.muli %radius, %s : i64
    layout.store %r, %out, @comp_style::@radius : i64, !llvm.ptr
    layout.store %material, %out, @comp_style::@material : i64, !llvm.ptr
    layout.store %shadow, %out, @comp_style::@shadow : i64, !llvm.ptr
    layout.store %c0, %out, @comp_style::@border_w : i64, !llvm.ptr
    layout.store %role, %out, @comp_style::@border_color : i64, !llvm.ptr
    %sflags1 = arith.constant 0 : i64
    layout.store %sflags1, %out, @comp_style::@flags : i64, !llvm.ptr
    return
  }

  func.func @chrome_time(%buf: !llvm.ptr, %cap: i64, %pattern: !llvm.ptr, %t: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %z8 = arith.constant 0 : i8
    %tzsz = layout.size @tz
    %tmsz = layout.size @tm_local
    %tz = llvm.alloca %tzsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tm = llvm.alloca %tmsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // The zone in effect; a zeroed record (UTC) when it is invalid.
    %x = llvm.call @memset(%tz, %z8, %tzsz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %zr = llvm.call @settings_tz(%tz) : (!llvm.ptr) -> i64
    %zbad = arith.cmpi slt, %zr, %c0 : i64
    scf.if %zbad {
      %y = llvm.call @memset(%tz, %z8, %tzsz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    }
    %e = llvm.call @tz_local(%tz, %t, %tm) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %bad = arith.cmpi slt, %e, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %e : i64
    } else {
      %n = llvm.call @time_fmt(%buf, %cap, %pattern, %tm) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %n : i64
    }
    return %r : i64
  }

  func.func @chrome_measure(%face: i64, %px: i64, %str: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %e = llvm.call @text_measure(%face, %px, %str, %len, %out) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %bad = arith.cmpi slt, %e, %c0 : i64
    %w = llvm.load %out : !llvm.ptr -> i64
    %r = arith.select %bad, %e, %w : i64
    return %r : i64
  }

  func.func @chrome_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @state : !llvm.ptr
    %sz = layout.size @chrome
    %st = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%enomem : i64), ^claim
  ^claim:
    // One start wins (the state is published by the claim itself).
    %sv = llvm.ptrtoint %st : !llvm.ptr to i64
    %x = llvm.cmpxchg %g, %c0, %sv acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
    %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
    cf.cond_br %won, ^task, ^lost
  ^lost:
    llvm.call @free(%st) : (!llvm.ptr) -> ()
    cf.br ^ret(%ebusy : i64)
  ^task:
    // The task first (it waits for @go), so a failed spawn leaves nothing
    // registered: the state is withdrawn and freed.
    %task = work.spawn @loop(%st) interactive
    %notask = llvm.icmp "eq" %task, %null : !llvm.ptr
    cf.cond_br %notask, ^nomem, ^run
  ^nomem:
    llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.call @free(%st) : (!llvm.ptr) -> ()
    cf.br ^ret(%enomem : i64)
  ^run:
    // The loop runs until poweroff: nobody joins it.
    llvm.call @sched_detach(%task) : (!llvm.ptr) -> ()
    // The components register before the first round: it draws them
    // all, and chrome_start returns once it has (their layers are shown
    // and committed before desktop_ready asks for the "desktop" report).
    %r1 = llvm.call @bar_start() : () -> i64
    %r2 = llvm.call @dock_start() : () -> i64
    %r3 = llvm.call @cards_start() : () -> i64
    %r4 = llvm.call @osd_start() : () -> i64
    %b1 = arith.cmpi slt, %r1, %c0 : i64
    %b2 = arith.cmpi slt, %r2, %c0 : i64
    %b3 = arith.cmpi slt, %r3, %c0 : i64
    %e34 = arith.select %b3, %r3, %r4 : i64
    %e234 = arith.select %b2, %r2, %e34 : i64
    %e = arith.select %b1, %r1, %e234 : i64
    %go = layout.addr %st, @chrome::@go : !llvm.ptr
    work.wake %go, %c0
    %ready = layout.addr %st, @chrome::@ready : !llvm.ptr
    %v = work.wait %ready
    cf.br ^ret(%e : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
