// Coarse timers (spec 4.3): a hierarchical timing wheel per CPU
// (Varghese & Lauck, "Hashed and Hierarchical Timing Wheels", SOSP 1987),
// for the many network timers (retransmission, delayed ACK, keepalive,
// lease renewal) that need millisecond granularity, cheap insertion and
// cheap cancellation.  Exact timers use the per-CPU heap (sched/timer.mlir).
//
// Four levels of 64 slots; level L covers deltas below 64^(L+1) ticks of
// 1 ms (64 ms, 4.1 s, 262 s, 4.7 h; longer delays are clamped to the top
// level and re-cascaded).  Insert and cancel are O(1); each tick fires the
// current level-0 slot and, when a lower level wraps, re-files the next
// slot of the level above (each timer is cascaded at most once per level).
// The wheel is advanced from the scheduler tick (sched_timer_tick), so
// callbacks run in interrupt context with interrupts disabled.
//
// Timer node: @wheel_timer (guest/layout/wheel.mlir, caller-owned): an
// @ilist_node (lib/container/ilist.mlir) on its slot's list, owner the CPU
// while pending, else the running-callback state of sched/timerfire.mlir
// (-1 idle, -2 - cpu while its callback runs on cpu).
// Slot lists are FIFO (il_push_back; a cascade pops from the front and
// files at the back), so timers with one expiry fire in arming order.
// A tick moves each expired slot list to the ready list in O(1)
// (il_splice_back, so a catch-up over several ticks keeps expiry order);
// the ready timers stay pending on the wheel lock until each is popped to
// run, so wheel_cancel can still remove one, and re-arming one from another
// CPU is refused (-EBUSY) instead of relinking a node that is still listed.
// wheel_cancel returns only after a running callback finished (unless it is
// called from that callback's own CPU), so the caller may free the node.
//
// Budgeted expiry (spec 20.3).  The ready list lives in the wheel
// (@wheel::@ready), and one wheel_advance call runs at most WHEEL_BUDGET
// (64) callbacks; the rest stay ready, and wheel_next_ns asks for the next
// batch WHEEL_CONT_NS (50 us) later, so a burst of simultaneous expiries is
// worked off in slices between which the interrupted task and other
// interrupts (input) run, instead of in one long interrupt.
//
// Tickless support.  @wheel::@pending counts the timers filed or ready.
// wheel_next_ns(cpu, now) is the time of the wheel's next event: INT64_MAX
// when empty, the continuation when callbacks are left, else the first
// tick with a non-empty level-0 slot or a non-empty upper slot to cascade:
// a per-level 64-bit occupancy word (@wheel::@occupied, as Linux's
// timer_base pending_map) rotated to the current slot gives each level's
// next one with one count-trailing-zeros, O(levels) instead of the 256
// list heads a slot scan reads; a cancel leaves its bit, cleared when
// next_tick meets the empty slot.  wheel_add_on calls timer_kick for the
// expiry, so a CPU whose timer is stopped or armed later re-arms (an IPI
// when it is another CPU, coalesced by sched/timer.mlir).  wheel_advance
// skips a run of more than 64 ticks with no event in one step, so catching
// up after a long tickless period costs O(events) instead of O(elapsed
// ticks).
// Wheel per CPU: @wheel, slots [WHEEL_LEVELS][WHEEL_SLOTS], guarded by an
// MCS queue lock (core/sync.mlir; the node in the locking function's
// frame), always taken with interrupts off: the owner's tick contends with
// every CPU that arms (wheel_add_on) or cancels a timer on that wheel, and
// MCS serves them in FIFO order, each spinning on its own cache line.
//
//   wheel_timer_init(t, fn, arg)
//   wheel_add(t, delay_ms) -> 0|-EBUSY     arm on this CPU (t idle)
//   wheel_add_on(t, delay_ms, cpu) -> 0|-EBUSY   arm on cpu's wheel (from
//                                          any CPU; fires from cpu's tick)
//   wheel_cancel(t) -> 1 removed | 0 not pending
//   wheel_pending(t) -> i1
//   wheel_advance(cpu, now_ns) -> timers fired   scheduler tick hook (the
//                                          tick passes the coarse time of
//                                          sched/account.mlir)
module {
  llvm.mlir.global internal @wheels(dense<0> : tensor<33792xi64>) {alignment = 64 : i64} : !llvm.array<33792 x i64>
  llvm.func @mcs_lock(!llvm.ptr, !llvm.ptr)
  llvm.func @trace_timer(!llvm.ptr)
  llvm.func @mcs_unlock(!llvm.ptr, !llvm.ptr)
  llvm.func @cpu_id() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @il_init(!llvm.ptr)
  llvm.func @il_push_back(!llvm.ptr, !llvm.ptr)
  llvm.func @il_remove(!llvm.ptr)
  llvm.func @il_pop(!llvm.ptr) -> !llvm.ptr
  llvm.func @il_splice_back(!llvm.ptr, !llvm.ptr)
  llvm.func @timer_fire_begin(!llvm.ptr, i64)
  llvm.func @timer_fire_end(!llvm.ptr, i64)
  llvm.func @timer_fire_wait(!llvm.ptr)
  llvm.func @il_empty(!llvm.ptr) -> i1
  llvm.func @timer_kick(i64, i64)

  func.func private @wheel(%cpu: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @wheels : !llvm.ptr
    %sz = layout.size @wheel
    %o = arith.muli %cpu, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @slot(%w: !llvm.ptr, %level: i64, %i: i64) -> !llvm.ptr {
    %n = layout.constant @WHEEL_SLOTS
    %b = arith.muli %level, %n : i64
    %o = arith.addi %b, %i : i64
    %p = layout.addr %w, @wheel::@slots[%o] : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @now_tick() -> i64 {
    %ns = llvm.call @monotonic_ns() : () -> i64
    %ms = arith.constant 1000000 : i64
    %t = arith.divui %ns, %ms : i64
    return %t : i64
  }

  // Files t by its expiry relative to the wheel's current tick (lock held).
  func.func private @file(%w: !llvm.ptr, %t: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %c4096 = arith.constant 4096 : i64
    %c262144 = arith.constant 262144 : i64
    %top = arith.constant 16777215 : i64
    %nowp = layout.addr %w, @wheel::@tick : !llvm.ptr
    %now = llvm.load %nowp : !llvm.ptr -> i64
    %ep = layout.addr %t, @wheel_timer::@expiry : !llvm.ptr
    %exp0 = llvm.load %ep : !llvm.ptr -> i64
    // Already due: only a cascade at the expiry tick itself sees this
    // (wheel_add files at least one tick ahead); the current level-0 slot
    // fires right after the cascade in the same tick.
    %d0 = arith.subi %exp0, %now : i64
    %c0 = arith.constant 0 : i64
    %due = arith.cmpi sle, %d0, %c0 : i64
    %d1 = arith.select %due, %c0, %d0 : i64
    %d = arith.minui %d1, %top : i64
    %exp = arith.addi %now, %d : i64
    %l1 = arith.cmpi uge, %d, %c64 : i64
    %l2 = arith.cmpi uge, %d, %c4096 : i64
    %l3 = arith.cmpi uge, %d, %c262144 : i64
    %a = arith.extui %l1 : i1 to i64
    %b = arith.extui %l2 : i1 to i64
    %c = arith.extui %l3 : i1 to i64
    %ab = arith.addi %a, %b : i64
    %level = arith.addi %ab, %c : i64
    %sh = arith.muli %level, %c6 : i64
    %s0 = arith.shrui %exp, %sh : i64
    %idx = arith.andi %s0, %c63 : i64
    %head = func.call @slot(%w, %level, %idx) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %n = layout.addr %t, @wheel_timer::@node : !llvm.ptr
    llvm.call @il_push_back(%head, %n) : (!llvm.ptr, !llvm.ptr) -> ()
    %op = layout.addr %w, @wheel::@occupied[%level] : !llvm.ptr
    %ov = llvm.load %op : !llvm.ptr -> i64
    %bit = arith.shli %c1, %idx : i64
    %ov1 = arith.ori %ov, %bit : i64
    llvm.store %ov1, %op : i64, !llvm.ptr
    return
  }

  // Clears slot idx's occupancy bit at `level` (lock held).
  func.func private @vacate(%w: !llvm.ptr, %level: i64, %idx: i64) {
    %c1 = arith.constant 1 : i64
    %ones = arith.constant -1 : i64
    %op = layout.addr %w, @wheel::@occupied[%level] : !llvm.ptr
    %ov = llvm.load %op : !llvm.ptr -> i64
    %bit = arith.shli %c1, %idx : i64
    %keep = arith.xori %bit, %ones : i64
    %ov1 = arith.andi %ov, %keep : i64
    llvm.store %ov1, %op : i64, !llvm.ptr
    return
  }

  func.func @wheel_timer_init(%t: !llvm.ptr, %fn: !llvm.ptr, %arg: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %neg = arith.constant -1 : i64
    %n = layout.addr %t, @wheel_timer::@node : !llvm.ptr
    llvm.call @il_init(%n) : (!llvm.ptr) -> ()
    %ep = layout.addr %t, @wheel_timer::@expiry : !llvm.ptr
    llvm.store %c0, %ep : i64, !llvm.ptr
    %fp = layout.addr %t, @wheel_timer::@fn : !llvm.ptr
    llvm.store %fn, %fp : !llvm.ptr, !llvm.ptr
    %ap = layout.addr %t, @wheel_timer::@arg : !llvm.ptr
    llvm.store %arg, %ap : !llvm.ptr, !llvm.ptr
    %cp = layout.addr %t, @wheel_timer::@owner : !llvm.ptr
    llvm.store %neg, %cp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func @wheel_pending(%t: !llvm.ptr) -> i1 {
    %cp = layout.addr %t, @wheel_timer::@owner : !llvm.ptr
    %c = llvm.load %cp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %r = arith.cmpi sge, %c, %c0 : i64
    return %r : i1
  }

  // Arms t to fire `delay_ms` ticks from now on this CPU.
  func.func @wheel_add(%t: !llvm.ptr, %delay: i64) -> i64 {
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %r = func.call @wheel_add_on(%t, %delay, %cpu) : (!llvm.ptr, i64, i64) -> i64
    native.irq_restore %fl
    return %r : i64
  }

  // Arms t to fire `delay_ms` ticks from now on `cpu`'s wheel.
  func.func @wheel_add_on(%t: !llvm.ptr, %delay: i64, %cpu: i64) -> i64 {
    %lksz = layout.size @mcs_node
    %lkn = llvm.alloca %lksz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %busy = func.call @wheel_pending(%t) : (!llvm.ptr) -> i1
    %r = scf.if %busy -> (i64) {
      scf.yield %ebusy : i64
    } else {
      %fl = native.irq_save
      %w = func.call @wheel(%cpu) : (i64) -> !llvm.ptr
      %lk = layout.addr %w, @wheel::@lock : !llvm.ptr
      llvm.call @mcs_lock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
      %nowp = layout.addr %w, @wheel::@tick : !llvm.ptr
      %now0 = llvm.load %nowp : !llvm.ptr -> i64
      // A CPU's wheel starts at the first use.
      %fresh = arith.cmpi eq, %now0, %c0 : i64
      scf.if %fresh {
        %tk = func.call @now_tick() : () -> i64
        llvm.store %tk, %nowp : i64, !llvm.ptr
      }
      // Expiry from the clock: the wheel of a CPU whose tick has not run
      // for a while lags behind it, and a delay counted from that stale
      // tick would fire early once the wheel catches up.
      %wnow = llvm.load %nowp : !llvm.ptr -> i64
      %real = func.call @now_tick() : () -> i64
      %now = arith.maxui %wnow, %real : i64
      %d = arith.maxui %delay, %c1 : i64
      %exp = arith.addi %now, %d : i64
      %ep = layout.addr %t, @wheel_timer::@expiry : !llvm.ptr
      llvm.store %exp, %ep : i64, !llvm.ptr
      func.call @file(%w, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      %pp = layout.addr %w, @wheel::@pending : !llvm.ptr
      %pv = llvm.load %pp : !llvm.ptr -> i64
      %pv1 = arith.addi %pv, %c1 : i64
      llvm.store %pv1, %pp : i64, !llvm.ptr
      %cp = layout.addr %t, @wheel_timer::@owner : !llvm.ptr
      llvm.store %cpu, %cp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.call @mcs_unlock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
      %msns = arith.constant 1000000 : i64
      %expns = arith.muli %exp, %msns : i64
      llvm.call @timer_kick(%cpu, %expns) : (i64, i64) -> ()
      native.irq_restore %fl
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Removes t if pending.  The owner is re-checked under the wheel lock, so
  // a timer firing concurrently is either removed here or fired there.
  func.func @wheel_cancel(%t: !llvm.ptr) -> i64 {
    %lksz = layout.size @mcs_node
    %lkn = llvm.alloca %lksz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %cp = layout.addr %t, @wheel_timer::@owner : !llvm.ptr
    %cpu = llvm.load %cp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %pending = arith.cmpi sge, %cpu, %c0 : i64
    %r = scf.if %pending -> (i64) {
      %fl = native.irq_save
      %w = func.call @wheel(%cpu) : (i64) -> !llvm.ptr
      %lk = layout.addr %w, @wheel::@lock : !llvm.ptr
      llvm.call @mcs_lock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
      %still = llvm.load %cp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %mine = arith.cmpi eq, %still, %cpu : i64
      scf.if %mine {
        %n = layout.addr %t, @wheel_timer::@node : !llvm.ptr
        llvm.call @il_remove(%n) : (!llvm.ptr) -> ()
        %pp = layout.addr %w, @wheel::@pending : !llvm.ptr
        %pv = llvm.load %pp : !llvm.ptr -> i64
        %pv1 = arith.subi %pv, %c1 : i64
        llvm.store %pv1, %pp : i64, !llvm.ptr
        llvm.store %neg, %cp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      }
      llvm.call @mcs_unlock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
      native.irq_restore %fl
      %v = arith.extui %mine : i1 to i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    llvm.call @timer_fire_wait(%cp) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // The timer of list node n.
  func.func private @timer_of(%n: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %o = layout.offset @wheel_timer::@node
    %no = arith.subi %c0, %o : i64
    %t = llvm.getelementptr %n[%no] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %t : !llvm.ptr
  }

  // Re-files every timer of slot `idx` at `level` (lock held).  Each lands
  // on a lower level (its remaining delay is below this level's span), so
  // the slot drains (its bit is cleared first: filing sets the bits of
  // the slots the timers land in).
  func.func private @cascade(%w: !llvm.ptr, %level: i64, %idx: i64) {
    %z = llvm.mlir.zero : !llvm.ptr
    func.call @vacate(%w, %level, %idx) : (!llvm.ptr, i64, i64) -> ()
    %head = func.call @slot(%w, %level, %idx) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    scf.while : () -> () {
      %n = llvm.call @il_pop(%head) : (!llvm.ptr) -> !llvm.ptr
      %more = llvm.icmp "ne" %n, %z : !llvm.ptr
      scf.if %more {
        %t = func.call @timer_of(%n) : (!llvm.ptr) -> !llvm.ptr
        func.call @file(%w, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      scf.condition(%more)
    } do {
      scf.yield
    }
    return
  }

  // The first tick after the wheel's current one at which a level-0 slot
  // expires or a non-empty upper-level slot cascades; INT64_MAX when there
  // is none.  Lock held.  Per level the occupancy word rotated right by
  // the slot after the current one has bit j for the slot j + 1 ticks (of
  // that level) ahead, so its lowest set bit is the level's next event;
  // a bit whose slot a cancel emptied is cleared on the way (each such
  // bit once).  O(levels) word operations.
  func.func private @next_tick(%w: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %max = arith.constant 9223372036854775807 : i64
    %levels = layout.constant @WHEEL_LEVELS
    %nowp = layout.addr %w, @wheel::@tick : !llvm.ptr
    %tick = llvm.load %nowp : !llvm.ptr -> i64
    %best = scf.for %lvl = %c0 to %levels step %c1 iter_args(%b = %max) -> (i64) : i64 {
      %sh = arith.muli %lvl, %c6 : i64
      %base = arith.shrui %tick, %sh : i64
      %b1 = arith.addi %base, %c1 : i64
      %s = arith.andi %b1, %c63 : i64
      %op = layout.addr %w, @wheel::@occupied[%lvl] : !llvm.ptr
      %occ = llvm.load %op : !llvm.ptr -> i64
      %rot0 = llvm.intr.fshr(%occ, %occ, %s) : (i64, i64, i64) -> i64
      %found:2 = scf.while (%rot = %rot0) : (i64) -> (i64, i64) {
        %any = arith.cmpi ne, %rot, %c0 : i64
        %r:2 = scf.if %any -> (i1, i64) {
          %j = math.cttz %rot : i64
          %bj = arith.addi %s, %j : i64
          %i = arith.andi %bj, %c63 : i64
          %head = func.call @slot(%w, %lvl, %i) : (!llvm.ptr, i64, i64) -> !llvm.ptr
          %e = llvm.call @il_empty(%head) : (!llvm.ptr) -> i1
          scf.if %e {
            func.call @vacate(%w, %lvl, %i) : (!llvm.ptr, i64, i64) -> ()
          }
          %bk = arith.addi %b1, %j : i64
          %at = arith.shli %bk, %sh : i64
          %v = arith.select %e, %max, %at : i64
          scf.yield %e, %v : i1, i64
        } else {
          %f = arith.constant false
          scf.yield %f, %max : i1, i64
        }
        scf.condition(%r#0) %rot, %r#1 : i64, i64
      } do {
      ^bb0(%rot: i64, %v: i64):
        %rm = arith.subi %rot, %c1 : i64
        %next = arith.andi %rot, %rm : i64
        scf.yield %next : i64
      }
      %m = arith.minsi %b, %found#1 : i64
      scf.yield %m : i64
    }
    return %best : i64
  }

  // Time of the next event on `cpu`'s wheel (see Tickless support above).
  // Interrupts disabled.
  func.func @wheel_next_ns(%cpu: i64, %now_ns: i64) -> i64 {
    %lksz = layout.size @mcs_node
    %lkn = llvm.alloca %lksz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %max = arith.constant 9223372036854775807 : i64
    %msns = arith.constant 1000000 : i64
    %w = func.call @wheel(%cpu) : (i64) -> !llvm.ptr
    %lk = layout.addr %w, @wheel::@lock : !llvm.ptr
    llvm.call @mcs_lock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
    %pend = layout.load %w, @wheel::@pending : !llvm.ptr -> i64
    %none = arith.cmpi eq, %pend, %c0 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %max : i64
    } else {
      %ready = layout.addr %w, @wheel::@ready : !llvm.ptr
      %idle = llvm.call @il_empty(%ready) : (!llvm.ptr) -> i1
      %v = scf.if %idle -> (i64) {
        %t = func.call @next_tick(%w) : (!llvm.ptr) -> i64
        %far = arith.cmpi eq, %t, %max : i64
        %tn = arith.muli %t, %msns : i64
        %x = arith.select %far, %max, %tn : i64
        scf.yield %x : i64
      } else {
        %gap = layout.constant @WHEEL_CONT_NS
        %x = arith.addi %now_ns, %gap : i64
        scf.yield %x : i64
      }
      scf.yield %v : i64
    }
    llvm.call @mcs_unlock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
    return %r : i64
  }

  // Scheduler tick: run the wheel of `cpu` up to `now_ns`.  Each tick's
  // expired slot is appended to the wheel's ready list (il_splice_back, so
  // a catch-up over several ticks keeps expiry order); then at most
  // WHEEL_BUDGET ready timers are popped one at a time under the lock and
  // called after it.  Returns the number called.
  func.func @wheel_advance(%cpu: i64, %now_ns: i64) -> i64 {
    %lksz = layout.size @mcs_node
    %lkn = llvm.alloca %lksz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %w = func.call @wheel(%cpu) : (i64) -> !llvm.ptr
    %lk = layout.addr %w, @wheel::@lock : !llvm.ptr
    %msns = arith.constant 1000000 : i64
    %target = arith.divui %now_ns, %msns : i64
    %nowp = layout.addr %w, @wheel::@tick : !llvm.ptr
    %ready = layout.addr %w, @wheel::@ready : !llvm.ptr
    %pp = layout.addr %w, @wheel::@pending : !llvm.ptr
    llvm.call @mcs_lock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
    %start = llvm.load %nowp : !llvm.ptr -> i64
    %used = arith.cmpi ne, %start, %c0 : i64
    scf.if %used {
      scf.while : () -> () {
        %now = llvm.load %nowp : !llvm.ptr -> i64
        %behind = arith.cmpi slt, %now, %target : i64
        scf.condition(%behind)
      } do {
        // Skip a long run of ticks without an expiry or cascade.
        %now0 = llvm.load %nowp : !llvm.ptr -> i64
        %gap = arith.subi %target, %now0 : i64
        %long = arith.cmpi sgt, %gap, %c64 : i64
        scf.if %long {
          %nx = func.call @next_tick(%w) : (!llvm.ptr) -> i64
          %stop = arith.minsi %nx, %target : i64
          %skipto = arith.subi %stop, %c1 : i64
          %ahead = arith.cmpi sgt, %skipto, %now0 : i64
          scf.if %ahead {
            llvm.store %skipto, %nowp : i64, !llvm.ptr
          }
        }
        %now = llvm.load %nowp : !llvm.ptr -> i64
        %n1 = arith.addi %now, %c1 : i64
        llvm.store %n1, %nowp : i64, !llvm.ptr
        // Cascade upper levels whose lower level wrapped (highest first).
        %i0 = arith.andi %n1, %c63 : i64
        %wrap0 = arith.cmpi eq, %i0, %c0 : i64
        scf.if %wrap0 {
          %s1 = arith.shrui %n1, %c6 : i64
          %i1 = arith.andi %s1, %c63 : i64
          %wrap1 = arith.cmpi eq, %i1, %c0 : i64
          scf.if %wrap1 {
            %c12 = arith.constant 12 : i64
            %s2 = arith.shrui %n1, %c12 : i64
            %i2 = arith.andi %s2, %c63 : i64
            %wrap2 = arith.cmpi eq, %i2, %c0 : i64
            scf.if %wrap2 {
              %c18 = arith.constant 18 : i64
              %s3 = arith.shrui %n1, %c18 : i64
              %i3 = arith.andi %s3, %c63 : i64
              func.call @cascade(%w, %c3, %i3) : (!llvm.ptr, i64, i64) -> ()
            }
            func.call @cascade(%w, %c2, %i2) : (!llvm.ptr, i64, i64) -> ()
          }
          func.call @cascade(%w, %c1, %i1) : (!llvm.ptr, i64, i64) -> ()
        }
        // Level 0's slot: everything filed there expires at n1.
        %head = func.call @slot(%w, %c0, %i0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        llvm.call @il_splice_back(%ready, %head) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @vacate(%w, %c0, %i0) : (!llvm.ptr, i64, i64) -> ()
        scf.yield
      }
    }
    // Lock held at the top of each round; the callback runs unlocked.
    %budget = layout.constant @WHEEL_BUDGET
    %count = scf.while (%k = %c0) : (i64) -> i64 {
      %left = arith.cmpi ult, %k, %budget : i64
      %n = scf.if %left -> (!llvm.ptr) {
        %p = llvm.call @il_pop(%ready) : (!llvm.ptr) -> !llvm.ptr
        scf.yield %p : !llvm.ptr
      } else {
        scf.yield %z : !llvm.ptr
      }
      %got = llvm.icmp "ne" %n, %z : !llvm.ptr
      %t = func.call @timer_of(%n) : (!llvm.ptr) -> !llvm.ptr
      %cp = layout.addr %t, @wheel_timer::@owner : !llvm.ptr
      scf.if %got {
        %pv = llvm.load %pp : !llvm.ptr -> i64
        %pv1 = arith.subi %pv, %c1 : i64
        llvm.store %pv1, %pp : i64, !llvm.ptr
        llvm.call @timer_fire_begin(%cp, %cpu) : (!llvm.ptr, i64) -> ()
      }
      llvm.call @mcs_unlock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.if %got {
        %fp = layout.addr %t, @wheel_timer::@fn : !llvm.ptr
        %fn = llvm.load %fp : !llvm.ptr -> !llvm.ptr
        llvm.call @trace_timer(%fn) : (!llvm.ptr) -> ()
        %ap = layout.addr %t, @wheel_timer::@arg : !llvm.ptr
        %arg = llvm.load %ap : !llvm.ptr -> !llvm.ptr
        llvm.call %fn(%arg) : !llvm.ptr, (!llvm.ptr) -> ()
        // Not pending any more, unless the callback re-armed the node.
        llvm.call @timer_fire_end(%cp, %cpu) : (!llvm.ptr, i64) -> ()
        llvm.call @mcs_lock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %k1 = arith.addi %k, %c1 : i64
      %kn = arith.select %got, %k1, %k : i64
      scf.condition(%got) %kn : i64
    } do {
    ^bb0(%k: i64):
      scf.yield %k : i64
    }
    return %count : i64
  }

  // CPU hotplug (sched/hotplug.mlir): moves every pending timer of `from`'s
  // wheel to `to`'s, from `from` with interrupts disabled.  A timer already
  // due on the target goes to its ready list, the rest are filed by
  // expiry; the owner field follows (stores under both wheel locks, taken
  // in CPU order).  `to` is kicked to re-arm.  O(timers + slots).
  func.func @wheel_cpu_migrate(%from: i64, %to: i64) {
    %lksz = layout.size @mcs_node
    %na = llvm.alloca %lksz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %nb = llvm.alloca %lksz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %wf = func.call @wheel(%from) : (i64) -> !llvm.ptr
    %wt = func.call @wheel(%to) : (i64) -> !llvm.ptr
    %first = arith.cmpi ult, %from, %to : i64
    %wa = arith.select %first, %wf, %wt : !llvm.ptr
    %wb = arith.select %first, %wt, %wf : !llvm.ptr
    %la = layout.addr %wa, @wheel::@lock : !llvm.ptr
    %lb = layout.addr %wb, @wheel::@lock : !llvm.ptr
    llvm.call @mcs_lock(%la, %na) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @mcs_lock(%lb, %nb) : (!llvm.ptr, !llvm.ptr) -> ()
    %tp = layout.addr %wt, @wheel::@tick : !llvm.ptr
    %t0 = llvm.load %tp : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %t0, %c0 : i64
    scf.if %fresh {
      %tk = func.call @now_tick() : () -> i64
      llvm.store %tk, %tp : i64, !llvm.ptr
    }
    %tick = llvm.load %tp : !llvm.ptr -> i64
    %rt = layout.addr %wt, @wheel::@ready : !llvm.ptr
    %ppf = layout.addr %wf, @wheel::@pending : !llvm.ptr
    %ppt = layout.addr %wt, @wheel::@pending : !llvm.ptr
    %nslots = arith.constant 257 : i64
    %c256 = arith.constant 256 : i64
    scf.for %i = %c0 to %nslots step %c1 : i64 {
      %isready = arith.cmpi eq, %i, %c256 : i64
      %src = scf.if %isready -> (!llvm.ptr) {
        %r = layout.addr %wf, @wheel::@ready : !llvm.ptr
        scf.yield %r : !llvm.ptr
      } else {
        %s = layout.addr %wf, @wheel::@slots[%i] : !llvm.ptr
        scf.yield %s : !llvm.ptr
      }
      scf.while : () -> () {
        %n = llvm.call @il_pop(%src) : (!llvm.ptr) -> !llvm.ptr
        %more = llvm.icmp "ne" %n, %z : !llvm.ptr
        scf.if %more {
          %t = func.call @timer_of(%n) : (!llvm.ptr) -> !llvm.ptr
          %exp = layout.load %t, @wheel_timer::@expiry : !llvm.ptr -> i64
          %due = arith.cmpi sle, %exp, %tick : i64
          scf.if %due {
            llvm.call @il_push_back(%rt, %n) : (!llvm.ptr, !llvm.ptr) -> ()
          } else {
            func.call @file(%wt, %t) : (!llvm.ptr, !llvm.ptr) -> ()
          }
          %cp = layout.addr %t, @wheel_timer::@owner : !llvm.ptr
          llvm.store %to, %cp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          %pf = llvm.load %ppf : !llvm.ptr -> i64
          %pf1 = arith.subi %pf, %c1 : i64
          llvm.store %pf1, %ppf : i64, !llvm.ptr
          %pt = llvm.load %ppt : !llvm.ptr -> i64
          %pt1 = arith.addi %pt, %c1 : i64
          llvm.store %pt1, %ppt : i64, !llvm.ptr
        }
        scf.condition(%more)
      } do {
        scf.yield
      }
    }
    %levels = layout.constant @WHEEL_LEVELS
    scf.for %l = %c0 to %levels step %c1 : i64 {
      %op = layout.addr %wf, @wheel::@occupied[%l] : !llvm.ptr
      llvm.store %c0, %op : i64, !llvm.ptr
    }
    llvm.call @mcs_unlock(%lb, %nb) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @mcs_unlock(%la, %na) : (!llvm.ptr, !llvm.ptr) -> ()
    %now = llvm.call @monotonic_ns() : () -> i64
    llvm.call @timer_kick(%to, %now) : (i64, i64) -> ()
    return
  }
}
