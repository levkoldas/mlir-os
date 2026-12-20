// System statistics for the desktop (the system monitor window, the bar's
// status items): CPU utilisation in total and per CPU, memory, network
// throughput, store usage and scheduler load, sampled once a second while
// anyone is subscribed and not at all otherwise (Still Water: no timer,
// no wake-up, no reading with no subscriber).
//
// Sampling.  A continuation (work.start, batch class: no stack of its
// own) parks on a wait object with no deadline while nobody subscribes.
// The first subscription wakes it: it takes a baseline reading of every
// counter and then waits with a deadline on an absolute 1 s grid (the
// grid from the baseline, a late wake-up skips the points it missed; the
// deadline is the frame's exact timer, sched/wait.mlir
// wait_deadline_arm).  At each deadline it reads the counters again,
// derives a snapshot from the two readings, and calls every subscriber.
// When the last subscriber leaves it wakes the continuation at once, which
// cancels its timer and parks again.
//
// Readings (sysstat_read, O(CPUs)): per CPU the idle and busy task-clock
// nanoseconds since the CPU entered the scheduler (sched/account.mlir
// sched_cpu_stat 8 and 9: Linux /proc/stat's idle and busy split, NO_HZ
// exact idle accounting; interrupt and steal time count in neither), NIC
// bytes received and sent (net_stat 12, 13), link state, context switches,
// interrupts taken, free and managed pages (mm/phys.mlir), the default
// store's segments and free segments (store_stat 3, 2), tasks running or
// queued per CPU (sched_cpu_load) and tasks on the registry.
// Derivation (sysstat_derive, pure, O(CPUs)): over the interval dt
// between two readings, utilisation = Δbusy / (Δbusy + Δidle) in permille,
// rounded to nearest (as top and /proc/stat readers compute it: from
// deltas of cumulative counters, never from instantaneous states), per
// CPU and summed over CPUs; a rate = Δcount 10^9 / dt per second, rounded
// (binary64 intermediate: exact below 2^53); a counter that went
// backwards counts 0.
// Memory used = (managed - free) pages times SYSSTAT_PAGE_BYTES; store
// bytes = segments times the store's STORE_SEG_BYTES.
//
// History: sysstat_history reads the per-second rows core/metrics.mlir
// keeps (metrics_history: about 17 minutes since boot), so a monitor
// opening fills its graphs at once; rates come from consecutive rows the
// same way (so n rows yield n - 1).
//
// API (snap: a @sysstat_snap, guest/layout/sysstat.mlir, fields and units
// documented there):
//   sysstat_start() -> 0 | -EBUSY (started) | -ENOMEM   (kmain)
//   sysstat_subscribe(fn, ctx) -> handle | -EINVAL (fn null) | -ENOSPC
//       (SYSSTAT_SUBS) | -ENODEV (not started): fn(ctx, snap) about once
//       a second, the first one second after the first subscription.  fn
//       runs in the sampler's continuation: it must not block (copy what
//       it needs, edit its own scene state, wake its own task); snap is
//       valid during the call.  fn may (un)subscribe, itself included.
//   sysstat_unsubscribe(handle) -> 0 | -ENOENT | -ENODEV: once it
//       returns, fn is not running and is not called again (a call in
//       progress on another task is waited for; from fn itself it returns
//       at once).  The last one stops the sampling.
//   sysstat_snapshot(out) -> 0 | -ENODATA (no sample yet) | -ENODEV: the
//       latest snapshot
//   sysstat_history(out, max) -> n | -EINVAL (max < 1) | -ENODEV (no
//       metrics) | -ENOMEM: the newest n <= max rows, oldest first,
//       column-major (out[c * max + i], SYSSTAT_HCOLS columns): time ns,
//       CPU busy permille, rx bytes/s, tx bytes/s, memory used bytes.
//       O(metrics rows kept)
//   sysstat_stat(key) -> value | -EINVAL | -ENODEV: SYSSTAT_SAMPLES,
//       SYSSTAT_ARMED (1 while the sampler waits with a deadline),
//       SYSSTAT_SUBSCRIBERS
//   sysstat_read(raw)                      the counters now (@sysstat_raw)
//   sysstat_derive(prev, cur, snap)        the snapshot of the interval
//       prev -> cur (seq left 0)
//   sysstat_util(dbusy, didle) -> permille, 0 when both are 0
//   sysstat_rate(delta, dt_ns) -> per second, 0 when dt_ns <= 0
// Concurrency: one spinlock (irqsave) orders subscriptions, the
// snapshot and the callback hand-off; callbacks run outside it.
module {
  llvm.mlir.global internal @sysstat_state() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  llvm.mlir.global external @cpu_count() : i64

  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @monotonic_ns() -> i64
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @sched_yield()
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @sched_cpu_stat(i64, i64) -> i64
  llvm.func @sched_cpu_load(i64) -> i64
  llvm.func @sched_task_count() -> i64
  llvm.func @sched_switch_count() -> i64
  llvm.func @isr_entry_count_get() -> i64
  llvm.func @net_stat(i64) -> i64
  llvm.func @net_link_up() -> i64
  llvm.func @phys_free_pages() -> i64
  llvm.func @phys_total_pages() -> i64
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @store_stat(!llvm.ptr, i64) -> i64
  llvm.func @metrics_history(!llvm.ptr, i64) -> i64
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)

  func.func private @state() -> !llvm.ptr {
    %g = llvm.mlir.addressof @sysstat_state : !llvm.ptr
    %m = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %m : !llvm.ptr
  }

  //===-- arithmetic ---------------------------------------------------------===//

  // round(a b / c) for a, b >= 0, c > 0, in binary64 (exact while
  // a b < 2^53; within 2^-53 relative beyond).
  func.func private @muldiv(%a: i64, %b: i64, %c: i64) -> i64 {
    %half = arith.constant 0.5 : f64
    %af = arith.sitofp %a : i64 to f64
    %bf = arith.sitofp %b : i64 to f64
    %cf = arith.sitofp %c : i64 to f64
    %p = arith.mulf %af, %bf : f64
    %q = arith.divf %p, %cf : f64
    %r = arith.addf %q, %half : f64
    %f = math.floor %r : f64
    %i = arith.fptosi %f : f64 to i64
    return %i : i64
  }

  func.func @sysstat_util(%db: i64, %di: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c1000 = arith.constant 1000 : i64
    %b = arith.maxsi %db, %c0 : i64
    %i = arith.maxsi %di, %c0 : i64
    %tot = arith.addi %b, %i : i64
    %none = arith.cmpi eq, %tot, %c0 : i64
    %den = arith.maxsi %tot, %c1 : i64
    %r = func.call @muldiv(%b, %c1000, %den) : (i64, i64, i64) -> i64
    %res = arith.select %none, %c0, %r : i64
    return %res : i64
  }

  func.func @sysstat_rate(%d: i64, %dt: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sec = arith.constant 1000000000 : i64
    %pos = arith.cmpi sgt, %dt, %c0 : i64
    %dd = arith.maxsi %d, %c0 : i64
    %den = arith.maxsi %dt, %c1 : i64
    %r = func.call @muldiv(%dd, %sec, %den) : (i64, i64, i64) -> i64
    %res = arith.select %pos, %r, %c0 : i64
    return %res : i64
  }

  func.func @sysstat_read(%raw: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n0 = llvm.load %cg atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %maxc = layout.constant @MAX_CPUS
    %n = arith.minsi %n0, %maxc : i64
    %t = llvm.call @monotonic_ns() : () -> i64
    layout.store %t, %raw, @sysstat_raw::@t_ns : i64, !llvm.ptr
    layout.store %n, %raw, @sysstat_raw::@ncpu : i64, !llvm.ptr
    %run = scf.for %c = %c0 to %n step %c1 iter_args(%q = %c0) -> (i64) : i64 {
      %i0 = llvm.call @sched_cpu_stat(%c, %c8) : (i64, i64) -> i64
      %b0 = llvm.call @sched_cpu_stat(%c, %c9) : (i64, i64) -> i64
      %i = arith.maxsi %i0, %c0 : i64
      %b = arith.maxsi %b0, %c0 : i64
      layout.store %i, %raw, @sysstat_raw::@idle[%c] : i64, !llvm.ptr
      layout.store %b, %raw, @sysstat_raw::@busy[%c] : i64, !llvm.ptr
      %l = llvm.call @sched_cpu_load(%c) : (i64) -> i64
      %q1 = arith.addi %q, %l : i64
      scf.yield %q1 : i64
    }
    layout.store %run, %raw, @sysstat_raw::@runnable : i64, !llvm.ptr
    %rx = llvm.call @net_stat(%c12) : (i64) -> i64
    %tx = llvm.call @net_stat(%c13) : (i64) -> i64
    layout.store %rx, %raw, @sysstat_raw::@rx : i64, !llvm.ptr
    layout.store %tx, %raw, @sysstat_raw::@tx : i64, !llvm.ptr
    %ln = llvm.call @net_link_up() : () -> i64
    layout.store %ln, %raw, @sysstat_raw::@link : i64, !llvm.ptr
    %sw = llvm.call @sched_switch_count() : () -> i64
    layout.store %sw, %raw, @sysstat_raw::@switches : i64, !llvm.ptr
    %irq = llvm.call @isr_entry_count_get() : () -> i64
    layout.store %irq, %raw, @sysstat_raw::@irqs : i64, !llvm.ptr
    %fp = llvm.call @phys_free_pages() : () -> i64
    %tp = llvm.call @phys_total_pages() : () -> i64
    layout.store %fp, %raw, @sysstat_raw::@free_pages : i64, !llvm.ptr
    layout.store %tp, %raw, @sysstat_raw::@total_pages : i64, !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %st, %z : !llvm.ptr
    %segs:2 = scf.if %has -> (i64, i64) {
      %a = llvm.call @store_stat(%st, %c3) : (!llvm.ptr, i64) -> i64
      %b = llvm.call @store_stat(%st, %c2) : (!llvm.ptr, i64) -> i64
      scf.yield %a, %b : i64, i64
    } else {
      scf.yield %c0, %c0 : i64, i64
    }
    layout.store %segs#0, %raw, @sysstat_raw::@store_segs : i64, !llvm.ptr
    layout.store %segs#1, %raw, @sysstat_raw::@store_free : i64, !llvm.ptr
    %tk = llvm.call @sched_task_count() : () -> i64
    layout.store %tk, %raw, @sysstat_raw::@tasks : i64, !llvm.ptr
    return
  }

  func.func @sysstat_derive(%p: !llvm.ptr, %c: !llvm.ptr, %s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t0 = layout.load %p, @sysstat_raw::@t_ns : !llvm.ptr -> i64
    %t1 = layout.load %c, @sysstat_raw::@t_ns : !llvm.ptr -> i64
    %dt0 = arith.subi %t1, %t0 : i64
    %dt = arith.maxsi %dt0, %c0 : i64
    layout.store %t1, %s, @sysstat_snap::@t_ns : i64, !llvm.ptr
    layout.store %dt, %s, @sysstat_snap::@dt_ns : i64, !llvm.ptr
    layout.store %c0, %s, @sysstat_snap::@seq : i64, !llvm.ptr
    %n = layout.load %c, @sysstat_raw::@ncpu : !llvm.ptr -> i64
    %pn = layout.load %p, @sysstat_raw::@ncpu : !llvm.ptr -> i64
    layout.store %n, %s, @sysstat_snap::@ncpu : i64, !llvm.ptr
    %sums:2 = scf.for %k = %c0 to %n step %c1 iter_args(%sb = %c0, %si = %c0) -> (i64, i64) : i64 {
      // A CPU absent from the previous reading counts from zero.
      %was = arith.cmpi slt, %k, %pn : i64
      %b1 = layout.load %c, @sysstat_raw::@busy[%k] : !llvm.ptr -> i64
      %i1 = layout.load %c, @sysstat_raw::@idle[%k] : !llvm.ptr -> i64
      %b0r = layout.load %p, @sysstat_raw::@busy[%k] : !llvm.ptr -> i64
      %i0r = layout.load %p, @sysstat_raw::@idle[%k] : !llvm.ptr -> i64
      %b0 = arith.select %was, %b0r, %c0 : i64
      %i0 = arith.select %was, %i0r, %c0 : i64
      %db0 = arith.subi %b1, %b0 : i64
      %di0 = arith.subi %i1, %i0 : i64
      %db = arith.maxsi %db0, %c0 : i64
      %di = arith.maxsi %di0, %c0 : i64
      %u = func.call @sysstat_util(%db, %di) : (i64, i64) -> i64
      layout.store %u, %s, @sysstat_snap::@cpu_each[%k] : i64, !llvm.ptr
      %sb1 = arith.addi %sb, %db : i64
      %si1 = arith.addi %si, %di : i64
      scf.yield %sb1, %si1 : i64, i64
    }
    %all = func.call @sysstat_util(%sums#0, %sums#1) : (i64, i64) -> i64
    layout.store %all, %s, @sysstat_snap::@cpu_pm : i64, !llvm.ptr
    %pg = layout.constant @SYSSTAT_PAGE_BYTES
    %tp = layout.load %c, @sysstat_raw::@total_pages : !llvm.ptr -> i64
    %fp = layout.load %c, @sysstat_raw::@free_pages : !llvm.ptr -> i64
    %up0 = arith.subi %tp, %fp : i64
    %up = arith.maxsi %up0, %c0 : i64
    %mt = arith.muli %tp, %pg : i64
    %mu = arith.muli %up, %pg : i64
    layout.store %mt, %s, @sysstat_snap::@mem_total : i64, !llvm.ptr
    layout.store %mu, %s, @sysstat_snap::@mem_used : i64, !llvm.ptr
    %rx0 = layout.load %p, @sysstat_raw::@rx : !llvm.ptr -> i64
    %rx1 = layout.load %c, @sysstat_raw::@rx : !llvm.ptr -> i64
    %tx0 = layout.load %p, @sysstat_raw::@tx : !llvm.ptr -> i64
    %tx1 = layout.load %c, @sysstat_raw::@tx : !llvm.ptr -> i64
    %drx = arith.subi %rx1, %rx0 : i64
    %dtx = arith.subi %tx1, %tx0 : i64
    %rxr = func.call @sysstat_rate(%drx, %dt) : (i64, i64) -> i64
    %txr = func.call @sysstat_rate(%dtx, %dt) : (i64, i64) -> i64
    layout.store %rxr, %s, @sysstat_snap::@rx_bps : i64, !llvm.ptr
    layout.store %txr, %s, @sysstat_snap::@tx_bps : i64, !llvm.ptr
    layout.store %rx1, %s, @sysstat_snap::@rx_bytes : i64, !llvm.ptr
    layout.store %tx1, %s, @sysstat_snap::@tx_bytes : i64, !llvm.ptr
    %ln = layout.load %c, @sysstat_raw::@link : !llvm.ptr -> i64
    layout.store %ln, %s, @sysstat_snap::@link : i64, !llvm.ptr
    %sg = layout.constant @STORE_SEG_BYTES
    %segs = layout.load %c, @sysstat_raw::@store_segs : !llvm.ptr -> i64
    %sfree = layout.load %c, @sysstat_raw::@store_free : !llvm.ptr -> i64
    %su0 = arith.subi %segs, %sfree : i64
    %su = arith.maxsi %su0, %c0 : i64
    %stt = arith.muli %segs, %sg : i64
    %stu = arith.muli %su, %sg : i64
    layout.store %stt, %s, @sysstat_snap::@store_total : i64, !llvm.ptr
    layout.store %stu, %s, @sysstat_snap::@store_used : i64, !llvm.ptr
    %run = layout.load %c, @sysstat_raw::@runnable : !llvm.ptr -> i64
    %tk = layout.load %c, @sysstat_raw::@tasks : !llvm.ptr -> i64
    layout.store %run, %s, @sysstat_snap::@runnable : i64, !llvm.ptr
    layout.store %tk, %s, @sysstat_snap::@tasks : i64, !llvm.ptr
    %sw0 = layout.load %p, @sysstat_raw::@switches : !llvm.ptr -> i64
    %sw1 = layout.load %c, @sysstat_raw::@switches : !llvm.ptr -> i64
    %ir0 = layout.load %p, @sysstat_raw::@irqs : !llvm.ptr -> i64
    %ir1 = layout.load %c, @sysstat_raw::@irqs : !llvm.ptr -> i64
    %dsw = arith.subi %sw1, %sw0 : i64
    %dir = arith.subi %ir1, %ir0 : i64
    %swr = func.call @sysstat_rate(%dsw, %dt) : (i64, i64) -> i64
    %irr = func.call @sysstat_rate(%dir, %dt) : (i64, i64) -> i64
    layout.store %swr, %s, @sysstat_snap::@switches_ps : i64, !llvm.ptr
    layout.store %irr, %s, @sysstat_snap::@irqs_ps : i64, !llvm.ptr
    return
  }

  //===-- sampler ------------------------------------------------------------===//

  // Calls every subscriber with the snapshot, one at a time; a slot is
  // read under the lock just before its call, so an unsubscription that
  // came first is never called.
  func.func private @notify(%m: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %lk = layout.addr %m, @sysstat::@lock : !llvm.ptr
    %snap = layout.addr %m, @sysstat::@snap : !llvm.ptr
    %self = llvm.call @sched_current() : () -> !llvm.ptr
    %ns = layout.constant @SYSSTAT_SUBS
    scf.for %i = %c0 to %ns step %c1 : i64 {
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %fn = layout.load %m, @sysstat::@fn[%i] : !llvm.ptr -> !llvm.ptr
      %ctx = layout.load %m, @sysstat::@ctx[%i] : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %fn, %z : !llvm.ptr
      scf.if %has {
        layout.store %self, %m, @sysstat::@caller : !llvm.ptr, !llvm.ptr
        layout.store %i, %m, @sysstat::@calling atomic release : i64, !llvm.ptr
      }
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      scf.if %has {
        llvm.call %fn(%ctx, %snap) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> ()
        layout.store %m1, %m, @sysstat::@calling atomic release : i64, !llvm.ptr
      }
    }
    return
  }

  // One sample: read, derive under the lock, previous := current, notify.
  func.func private @take(%m: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %prev = layout.addr %m, @sysstat::@prev : !llvm.ptr
    %cur = layout.addr %m, @sysstat::@cur : !llvm.ptr
    %snap = layout.addr %m, @sysstat::@snap : !llvm.ptr
    func.call @sysstat_read(%cur) : (!llvm.ptr) -> ()
    %lk = layout.addr %m, @sysstat::@lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    func.call @sysstat_derive(%prev, %cur, %snap) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %n = layout.load %m, @sysstat::@samples : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %m, @sysstat::@samples atomic release : i64, !llvm.ptr
    layout.store %n1, %snap, @sysstat_snap::@seq : i64, !llvm.ptr
    layout.store %c1, %m, @sysstat::@have : i64, !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    %rsz = layout.size @sysstat_raw
    %x = llvm.call @memcpy(%prev, %cur, %rsz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @notify(%m) : (!llvm.ptr) -> ()
    return
  }

  func.func private @sampler(%m: !llvm.ptr) attributes {work.continuation} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sec = layout.constant @SYSSTAT_PERIOD_NS
    %wake = layout.addr %m, @sysstat::@wake : !llvm.ptr
    cf.br ^loop
  ^loop:
    // Reset before reading the count: a subscription change after the
    // reset signals the object, so the wait below returns at once.
    llvm.call @wait_reset(%wake) : (!llvm.ptr) -> ()
    %n = layout.load %m, @sysstat::@nsubs atomic acquire : !llvm.ptr -> i64
    %idle = arith.cmpi eq, %n, %c0 : i64
    cf.cond_br %idle, ^park, ^subscribed
  ^park:
    layout.store %c0, %m, @sysstat::@armed atomic release : i64, !llvm.ptr
    %v = work.wait %wake
    cf.br ^loop
  ^subscribed:
    // Not armed (the first subscription, whether it came before the
    // first look or while parked): a fresh baseline and grid first, so
    // the first sample covers one period, never the time since boot.
    %a = layout.load %m, @sysstat::@armed : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %a, %c0 : i64
    cf.cond_br %fresh, ^baseline, ^armed
  ^baseline:
    %prev = layout.addr %m, @sysstat::@prev : !llvm.ptr
    func.call @sysstat_read(%prev) : (!llvm.ptr) -> ()
    %t0 = layout.load %prev, @sysstat_raw::@t_ns : !llvm.ptr -> i64
    %first = arith.addi %t0, %sec : i64
    layout.store %first, %m, @sysstat::@next : i64, !llvm.ptr
    layout.store %c1, %m, @sysstat::@armed atomic release : i64, !llvm.ptr
    cf.br ^loop
  ^armed:
    %dl = layout.load %m, @sysstat::@next : !llvm.ptr -> i64
    %w, %late = work.await %wake until %dl
    cf.cond_br %late, ^sample(%dl : i64), ^loop
  ^sample(%due: i64):
    func.call @take(%m) : (!llvm.ptr) -> ()
    // The next grid point after now.
    %now = llvm.call @monotonic_ns() : () -> i64
    %behind0 = arith.subi %now, %due : i64
    %behind = arith.maxsi %behind0, %c0 : i64
    %k0 = arith.divui %behind, %sec : i64
    %k = arith.addi %k0, %c1 : i64
    %adv = arith.muli %k, %sec : i64
    %next = arith.addi %due, %adv : i64
    layout.store %next, %m, @sysstat::@next : i64, !llvm.ptr
    cf.br ^loop
  }

  //===-- API ----------------------------------------------------------------===//

  func.func @sysstat_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @sysstat_state : !llvm.ptr
    %sz = layout.size @sysstat
    %m = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %m, %z : !llvm.ptr
    cf.cond_br %none, ^nomem, ^claim
  ^nomem:
    return %enomem : i64
  ^claim:
    %wake = layout.addr %m, @sysstat::@wake : !llvm.ptr
    llvm.call @wait_init(%wake) : (!llvm.ptr) -> ()
    layout.store %m1, %m, @sysstat::@calling : i64, !llvm.ptr
    // One start wins; the state is published before the sampler runs.
    %pair = llvm.cmpxchg %g, %z, %m acq_rel acquire : !llvm.ptr, !llvm.ptr
    %won = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
    cf.cond_br %won, ^spawn, ^busy
  ^busy:
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    return %ebusy : i64
  ^spawn:
    %ok = work.start @sampler(%m) batch
    cf.cond_br %ok, ^done, ^undo
  ^done:
    return %c0 : i64
  ^undo:
    llvm.store %z, %g atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    return %enomem : i64
  }

  func.func @sysstat_subscribe(%fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %enodev = arith.constant -19 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %m = func.call @state() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %m, %z : !llvm.ptr
    %nofn = llvm.icmp "eq" %fn, %z : !llvm.ptr
    cf.cond_br %nost, ^nodev, ^check
  ^nodev:
    return %enodev : i64
  ^check:
    cf.cond_br %nofn, ^bad, ^add
  ^bad:
    return %einval : i64
  ^add:
    %lk = layout.addr %m, @sysstat::@lock : !llvm.ptr
    %ns = layout.constant @SYSSTAT_SUBS
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %slot = scf.for %i = %c0 to %ns step %c1 iter_args(%s = %m1) -> (i64) : i64 {
      %f = layout.load %m, @sysstat::@fn[%i] : !llvm.ptr -> !llvm.ptr
      %free = llvm.icmp "eq" %f, %z : !llvm.ptr
      %unset = arith.cmpi slt, %s, %c0 : i64
      %take = arith.andi %free, %unset : i1
      %s1 = arith.select %take, %i, %s : i64
      scf.yield %s1 : i64
    }
    %found = arith.cmpi sge, %slot, %c0 : i64
    %first = scf.if %found -> (i1) {
      layout.store %fn, %m, @sysstat::@fn[%slot] : !llvm.ptr, !llvm.ptr
      layout.store %ctx, %m, @sysstat::@ctx[%slot] : !llvm.ptr, !llvm.ptr
      %n = layout.load %m, @sysstat::@nsubs : !llvm.ptr -> i64
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %m, @sysstat::@nsubs atomic release : i64, !llvm.ptr
      %f1 = arith.cmpi eq, %n, %c0 : i64
      scf.yield %f1 : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    scf.if %first {
      %wake = layout.addr %m, @sysstat::@wake : !llvm.ptr
      work.wake %wake, %c1
    }
    %r = arith.select %found, %slot, %enospc : i64
    return %r : i64
  }

  func.func @sysstat_unsubscribe(%h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %enodev = arith.constant -19 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %m = func.call @state() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %m, %z : !llvm.ptr
    cf.cond_br %nost, ^nodev, ^range
  ^nodev:
    return %enodev : i64
  ^range:
    %ns = layout.constant @SYSSTAT_SUBS
    %a = arith.cmpi sge, %h, %c0 : i64
    %b = arith.cmpi slt, %h, %ns : i64
    %in = arith.andi %a, %b : i1
    cf.cond_br %in, ^remove, ^absent
  ^absent:
    return %enoent : i64
  ^remove:
    %lk = layout.addr %m, @sysstat::@lock : !llvm.ptr
    %self = llvm.call @sched_current() : () -> !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %fn = layout.load %m, @sysstat::@fn[%h] : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %fn, %z : !llvm.ptr
    %res:3 = scf.if %has -> (i1, i1, i1) {
      layout.store %z, %m, @sysstat::@fn[%h] : !llvm.ptr, !llvm.ptr
      layout.store %z, %m, @sysstat::@ctx[%h] : !llvm.ptr, !llvm.ptr
      %n = layout.load %m, @sysstat::@nsubs : !llvm.ptr -> i64
      %n1 = arith.subi %n, %c1 : i64
      layout.store %n1, %m, @sysstat::@nsubs atomic release : i64, !llvm.ptr
      %last = arith.cmpi eq, %n1, %c0 : i64
      %cl = layout.load %m, @sysstat::@calling : !llvm.ptr -> i64
      %cs = layout.load %m, @sysstat::@caller : !llvm.ptr -> !llvm.ptr
      %busy = arith.cmpi eq, %cl, %h : i64
      %mine = llvm.icmp "eq" %cs, %self : !llvm.ptr
      %t = arith.constant true
      %other = arith.xori %mine, %t : i1
      %wait = arith.andi %busy, %other : i1
      %t2 = arith.constant true
      scf.yield %t2, %last, %wait : i1, i1, i1
    } else {
      %f = arith.constant false
      scf.yield %f, %f, %f : i1, i1, i1
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    cf.cond_br %res#0, ^after, ^absent
  ^after:
    scf.if %res#1 {
      %wake = layout.addr %m, @sysstat::@wake : !llvm.ptr
      work.wake %wake, %c0
    }
    // A call of this subscriber in progress on another task ends first.
    scf.if %res#2 {
      scf.while : () -> () {
        %cl = layout.load %m, @sysstat::@calling atomic acquire : !llvm.ptr -> i64
        %busy = arith.cmpi eq, %cl, %h : i64
        scf.condition(%busy)
      } do {
        llvm.call @sched_yield() : () -> ()
        scf.yield
      }
    }
    return %c0 : i64
  }

  func.func @sysstat_snapshot(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %enodata = arith.constant -61 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %m = func.call @state() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %m, %z : !llvm.ptr
    cf.cond_br %nost, ^nodev, ^copy
  ^nodev:
    return %enodev : i64
  ^copy:
    %lk = layout.addr %m, @sysstat::@lock : !llvm.ptr
    %snap = layout.addr %m, @sysstat::@snap : !llvm.ptr
    %ssz = layout.size @sysstat_snap
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %have = layout.load %m, @sysstat::@have : !llvm.ptr -> i64
    %has = arith.cmpi ne, %have, %c0 : i64
    scf.if %has {
      %x = llvm.call @memcpy(%out, %snap, %ssz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    %r = arith.select %has, %c0, %enodata : i64
    return %r : i64
  }

  func.func @sysstat_stat(%key: i64) -> i64 {
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %m = func.call @state() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %m, %z : !llvm.ptr
    cf.cond_br %nost, ^nodev, ^key
  ^nodev:
    return %enodev : i64
  ^key:
    %ks = layout.constant @SYSSTAT_SAMPLES
    %ka = layout.constant @SYSSTAT_ARMED
    %kn = layout.constant @SYSSTAT_SUBSCRIBERS
    %s = layout.load %m, @sysstat::@samples atomic acquire : !llvm.ptr -> i64
    %a = layout.load %m, @sysstat::@armed atomic acquire : !llvm.ptr -> i64
    %n = layout.load %m, @sysstat::@nsubs atomic acquire : !llvm.ptr -> i64
    %is = arith.cmpi eq, %key, %ks : i64
    %ia = arith.cmpi eq, %key, %ka : i64
    %in = arith.cmpi eq, %key, %kn : i64
    %r0 = arith.select %in, %n, %einval : i64
    %r1 = arith.select %ia, %a, %r0 : i64
    %r = arith.select %is, %s, %r1 : i64
    return %r : i64
  }

  func.func @sysstat_history(%out: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10000 = arith.constant 10000 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %pos = arith.cmpi sge, %max, %c1 : i64
    cf.cond_br %pos, ^alloc, ^bad
  ^bad:
    return %einval : i64
  ^alloc:
    // max + 1 metrics rows (each rate needs its previous row).
    %rows = arith.addi %max, %c1 : i64
    %cols = layout.constant @METRICS_COLS
    %words = arith.muli %rows, %cols : i64
    %bytes = arith.muli %words, %c8 : i64
    %tmp = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %tmp, %z : !llvm.ptr
    cf.cond_br %oom, ^nomem, ^read
  ^nomem:
    return %enomem : i64
  ^read:
    %n = llvm.call @metrics_history(%tmp, %rows) : (!llvm.ptr, i64) -> i64
    %err = arith.cmpi slt, %n, %c0 : i64
    cf.cond_br %err, ^fail(%n : i64), ^conv
  ^fail(%e: i64):
    llvm.call @free(%tmp) : (!llvm.ptr) -> ()
    return %e : i64
  ^conv:
    %pg = layout.constant @SYSSTAT_PAGE_BYTES
    %tp = llvm.call @phys_total_pages() : () -> i64
    %tb = arith.muli %tp, %pg : i64
    %n1 = arith.subi %n, %c1 : i64
    %k = arith.maxsi %n1, %c0 : i64
    scf.for %i = %c0 to %k step %c1 : i64 {
      %j = arith.addi %i, %c1 : i64
      %t0 = func.call @col(%tmp, %rows, %c0, %i) : (!llvm.ptr, i64, i64, i64) -> i64
      %t1 = func.call @col(%tmp, %rows, %c0, %j) : (!llvm.ptr, i64, i64, i64) -> i64
      %dt = arith.subi %t1, %t0 : i64
      %rx0 = func.call @col(%tmp, %rows, %c3, %i) : (!llvm.ptr, i64, i64, i64) -> i64
      %rx1 = func.call @col(%tmp, %rows, %c3, %j) : (!llvm.ptr, i64, i64, i64) -> i64
      %tx0 = func.call @col(%tmp, %rows, %c4, %i) : (!llvm.ptr, i64, i64, i64) -> i64
      %tx1 = func.call @col(%tmp, %rows, %c4, %j) : (!llvm.ptr, i64, i64, i64) -> i64
      %drx = arith.subi %rx1, %rx0 : i64
      %dtx = arith.subi %tx1, %tx0 : i64
      %rxr = func.call @sysstat_rate(%drx, %dt) : (i64, i64) -> i64
      %txr = func.call @sysstat_rate(%dtx, %dt) : (i64, i64) -> i64
      %free = func.call @col(%tmp, %rows, %c5, %j) : (!llvm.ptr, i64, i64, i64) -> i64
      %cpu = func.call @col(%tmp, %rows, %c6, %j) : (!llvm.ptr, i64, i64, i64) -> i64
      // Used = total (10000 - free) / 10000, free in 0.01 % units.
      %uf0 = arith.subi %c10000, %free : i64
      %uf = arith.maxsi %uf0, %c0 : i64
      %used = func.call @muldiv(%tb, %uf, %c10000) : (i64, i64, i64) -> i64
      func.call @put(%out, %max, %c0, %i, %t1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      func.call @put(%out, %max, %c1, %i, %cpu) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      func.call @put(%out, %max, %c2, %i, %rxr) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      func.call @put(%out, %max, %c3, %i, %txr) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      func.call @put(%out, %max, %c4, %i, %used) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    }
    llvm.call @free(%tmp) : (!llvm.ptr) -> ()
    return %k : i64
  }

  func.func private @col(%p: !llvm.ptr, %stride: i64, %c: i64, %i: i64) -> i64 {
    %o0 = arith.muli %c, %stride : i64
    %o = arith.addi %o0, %i : i64
    %q = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @put(%p: !llvm.ptr, %stride: i64, %c: i64, %i: i64, %v: i64) {
    %o0 = arith.muli %c, %stride : i64
    %o = arith.addi %o0, %i : i64
    %q = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }
}
