// Timers (spec 4.3): one 4-ary min-heap of timers per CPU, keyed by
// deadline (monotonic ns); O(log n) add and cancel (each timer records its
// heap slot).  Heap entries are {deadline, timer} pairs (@timer_ent), so
// sifting compares keys inside the array without loading the timers (the
// Go runtime's timerWhen copies); the array starts at TIMER_HEAP_MIN
// entries and doubles when full (copy amortised O(1) per add), so a CPU
// holds any number of timers while memory lasts.  Four children per node
// (Go's runtime timer heap, timerHeapN = 4; LaMarca & Ladner, "The
// Influence of Caches on the Performance of Heaps", JEA 1996): the 16-byte
// entries of a node's children span 64 bytes, and the depth is half a
// binary heap's.  Sifting moves a hole (Knuth, TAOCP 5.2.3): each level
// moves one entry and the sifted entry is stored once, so every entry
// written (and its timer's slot) is written once per move instead of
// twice per swap.  Measured by test_timer_heap_bench.
//
// Tickless (spec 5.2, 20.3).  After every expiry the CPU's LAPIC timer
// (vector 0xF0, core/lapic.mlir: TSC-deadline or one-shot) is armed for
// the earliest of its next events: the earliest exact timer, the timing
// wheel's next expiry or cascade (wheel_next_ns, read only when no
// scheduler tick runs: a running tick advances the wheel anyway) and the
// 1 ms scheduler tick when the CPU needs one (sched_tick_next: another
// task, deque item or deadline task to preempt for, or idle housekeeping);
// with none the timer is disarmed, so an idle CPU or one running a single
// task takes no periodic interrupt.  A deadline more than 100 us away is
// armed that much early (see arm).
//
// Remote insertion (spec 20.3).  An event queued for another CPU (an exact
// timer, a wheel timer from wheel_add_on, or work for a CPU whose tick is
// stopped) calls timer_kick(cpu, deadline): when that CPU's armed deadline
// (@timer_heap::@armed) is later, it gets one timer-kick IPI (vector 0xF2,
// TIMER_KICK_VECTOR), which re-arms it.  Kicks coalesce: the sender that
// moves @timer_heap::@kick from 0 to 1 sends the IPI, the target clears the
// flag before it re-arms, so later inserts either see the flag or are seen
// by that re-arm.  arm publishes -1 in @armed while it reads the events and
// a kicker treats -1 as later than anything; with both sides seq_cst a
// kicker that missed the new deadline inserted before arm read the queues
// (Dekker), so no insertion goes unnoticed.  O(1) per kick.
// Timer: @timer (guest/layout/timer.mlir); slot is the heap index, or the
// running-callback state of sched/timerfire.mlir (-1 idle, -2 - cpu while
// its callback runs on cpu).  timer_cancel returns only after a running
// callback finished, so stack-allocated timers are safe.  timer_add never
// waits: a timer whose callback is running on another CPU is queued on
// that CPU's heap (as Linux __mod_timer keeps a running timer on its
// base), whose expiry loop runs it only after the callback returned, so
// it cannot overlap itself, and a caller may arm it while holding a lock
// the callback takes (netdrv's transmit timer re-armed under the queue
// lock while its previous expiry waits for that lock on another CPU).
// Callbacks run in interrupt context with interrupts disabled.
module {
  // @timer_heap per CPU (entry array allocated by timer_cpu_start, grown
  // by timer_add).
  llvm.mlir.global internal @heaps(dense<0> : tensor<512xi64>) {alignment = 64 : i64} : !llvm.array<512 x i64>
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @trace_timer(!llvm.ptr)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sched_yield()
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @cpu_id() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @lapic_timer_arm_ns(i32, i64)
  llvm.func @lapic_timer_disarm()
  llvm.func @lapic_ipi(i32, i32)
  llvm.func @cpu_apic_id(i64) -> i64
  llvm.func @wheel_next_ns(i64, i64) -> i64
  llvm.func @sched_tick_next(i64, i64) -> i64
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_block(!llvm.ptr) -> i64
  llvm.func @wait_wake(!llvm.ptr, i64)
  llvm.func @timer_fire_begin(!llvm.ptr, i64)
  llvm.func @timer_fire_end(!llvm.ptr, i64)
  llvm.func @timer_fire_wait(!llvm.ptr)
  llvm.func @r0_panic(!llvm.ptr, i64)
  llvm.mlir.global internal constant @msg_twice("timer_add: timer already pending, callback\00")

  func.func private @heap(%cpu: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @heaps : !llvm.ptr
    %sz = layout.size @timer_heap
    %o = arith.muli %cpu, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // Address of heap entry i.
  func.func private @slot(%h: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %a = layout.load %h, @timer_heap::@slots : !llvm.ptr -> !llvm.ptr
    %esz = layout.size @timer_ent
    %o = arith.muli %i, %esz : i64
    %p = llvm.getelementptr %a[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @entry(%h: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = func.call @slot(%h, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = layout.load %p, @timer_ent::@timer : !llvm.ptr -> !llvm.ptr
    return %t : !llvm.ptr
  }
  func.func private @key(%h: !llvm.ptr, %i: i64) -> i64 {
    %p = func.call @slot(%h, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %k = layout.load %p, @timer_ent::@deadline : !llvm.ptr -> i64
    return %k : i64
  }
  // Entry i := {k, t}; t records its slot (release: an insert's @cpu store
  // comes first, see timer_cancel).
  func.func private @place(%h: !llvm.ptr, %i: i64, %k: i64, %t: !llvm.ptr) {
    %p = func.call @slot(%h, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %k, %p, @timer_ent::@deadline : i64, !llvm.ptr
    layout.store %t, %p, @timer_ent::@timer : !llvm.ptr, !llvm.ptr
    %sp = layout.addr %t, @timer::@slot : !llvm.ptr
    llvm.store %i, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // Makes room for one more entry (lock held): the array doubles (or is
  // first allocated) when full.  False when memory runs out.
  func.func private @reserve(%h: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %h, @timer_heap::@count : !llvm.ptr -> i64
    %cap = layout.load %h, @timer_heap::@cap : !llvm.ptr -> i64
    %room = arith.cmpi ult, %n, %cap : i64
    %ok = scf.if %room -> (i1) {
      %t = arith.constant true
      scf.yield %t : i1
    } else {
      %min = layout.constant @TIMER_HEAP_MIN
      %dbl = arith.shli %cap, %c1 : i64
      %ncap = arith.maxui %dbl, %min : i64
      %esz = layout.size @timer_ent
      %bytes = arith.muli %ncap, %esz : i64
      %na = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %got = llvm.icmp "ne" %na, %z : !llvm.ptr
      scf.if %got {
        %old = layout.load %h, @timer_heap::@slots : !llvm.ptr -> !llvm.ptr
        %used = arith.muli %n, %esz : i64
        %had = llvm.icmp "ne" %old, %z : !llvm.ptr
        scf.if %had {
          %cp = llvm.call @memcpy(%na, %old, %used) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          llvm.call @free(%old) : (!llvm.ptr) -> ()
        }
        layout.store %na, %h, @timer_heap::@slots : !llvm.ptr, !llvm.ptr
        layout.store %ncap, %h, @timer_heap::@cap : i64, !llvm.ptr
      }
      scf.yield %got : i1
    }
    return %ok : i1
  }
  func.func private @count(%h: !llvm.ptr) -> i64 {
    %p = layout.addr %h, @timer_heap::@count : !llvm.ptr
    %n = llvm.load %p : !llvm.ptr -> i64
    return %n : i64
  }
  func.func private @set_count(%h: !llvm.ptr, %n: i64) {
    %p = layout.addr %h, @timer_heap::@count : !llvm.ptr
    llvm.store %n, %p : i64, !llvm.ptr
    return
  }

  // Puts {k, t} into the hole at slot i0, moving the hole up past every
  // parent with a later key ((i - 1) / 4 is i's parent): each step moves
  // the parent down one level, and {k, t} is placed once at the end.
  func.func private @sift_up(%h: !llvm.ptr, %i0: i64, %k: i64, %t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %end = scf.while (%i = %i0) : (i64) -> i64 {
      %gt = arith.cmpi ugt, %i, %c0 : i64
      %go = scf.if %gt -> (i1) {
        %im = arith.subi %i, %c1 : i64
        %par = arith.shrui %im, %c2 : i64
        %kp = func.call @key(%h, %par) : (!llvm.ptr, i64) -> i64
        %lt = arith.cmpi slt, %k, %kp : i64
        scf.yield %lt : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i: i64):
      %im = arith.subi %i, %c1 : i64
      %par = arith.shrui %im, %c2 : i64
      %kp = func.call @key(%h, %par) : (!llvm.ptr, i64) -> i64
      %tp = func.call @entry(%h, %par) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @place(%h, %i, %kp, %tp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
      scf.yield %par : i64
    }
    func.call @place(%h, %end, %k, %t) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    return
  }

  // Puts {k, t} into the hole at slot i0, moving the hole down past the
  // earliest of the up to four children 4i + 1 .. 4i + 4 while that one's
  // key is earlier.
  func.func private @sift_down(%h: !llvm.ptr, %i0: i64, %k: i64, %t: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %n = func.call @count(%h) : (!llvm.ptr) -> i64
    %end:3 = scf.while (%i = %i0) : (i64) -> (i64, i64, i64) {
      %f0 = arith.muli %i, %c4 : i64
      %first = arith.addi %f0, %c1 : i64
      %has = arith.cmpi ult, %first, %n : i64
      %mk:2 = scf.if %has -> (i64, i64) {
        %lim0 = arith.addi %first, %c4 : i64
        %lim = arith.minui %lim0, %n : i64
        %k0 = func.call @key(%h, %first) : (!llvm.ptr, i64) -> i64
        %nx = arith.addi %first, %c1 : i64
        %best:2 = scf.for %j = %nx to %lim step %c1 iter_args(%bm = %first, %bk = %k0) -> (i64, i64) : i64 {
          %kj = func.call @key(%h, %j) : (!llvm.ptr, i64) -> i64
          %lt = arith.cmpi slt, %kj, %bk : i64
          %m1 = arith.select %lt, %j, %bm : i64
          %k1 = arith.select %lt, %kj, %bk : i64
          scf.yield %m1, %k1 : i64, i64
        }
        scf.yield %best#0, %best#1 : i64, i64
      } else {
        scf.yield %i, %k : i64, i64
      }
      %go = arith.cmpi slt, %mk#1, %k : i64
      scf.condition(%go) %i, %mk#0, %mk#1 : i64, i64, i64
    } do {
    ^bb0(%i: i64, %m: i64, %km: i64):
      %tm = func.call @entry(%h, %m) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @place(%h, %i, %km, %tm) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
      scf.yield %m : i64
    }
    func.call @place(%h, %end#0, %k, %t) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    return
  }

  // Removes slot i (lock held): the last entry fills its hole, sifted up
  // when it is earlier than i's parent, else down.
  func.func private @remove_at(%h: !llvm.ptr, %i: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %neg = arith.constant -1 : i64
    %n = func.call @count(%h) : (!llvm.ptr) -> i64
    %last = arith.subi %n, %c1 : i64
    %t = func.call @entry(%h, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %sp = layout.addr %t, @timer::@slot : !llvm.ptr
    llvm.store %neg, %sp : i64, !llvm.ptr
    func.call @set_count(%h, %last) : (!llvm.ptr, i64) -> ()
    %notlast = arith.cmpi ne, %i, %last : i64
    scf.if %notlast {
      %km = func.call @key(%h, %last) : (!llvm.ptr, i64) -> i64
      %m = func.call @entry(%h, %last) : (!llvm.ptr, i64) -> !llvm.ptr
      %top = arith.cmpi eq, %i, %c0 : i64
      %up = scf.if %top -> (i1) {
        %f = arith.constant false
        scf.yield %f : i1
      } else {
        %im = arith.subi %i, %c1 : i64
        %par = arith.shrui %im, %c2 : i64
        %kp = func.call @key(%h, %par) : (!llvm.ptr, i64) -> i64
        %lt = arith.cmpi slt, %km, %kp : i64
        scf.yield %lt : i1
      }
      scf.if %up {
        func.call @sift_up(%h, %i, %km, %m) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
      } else {
        func.call @sift_down(%h, %i, %km, %m) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
      }
    }
    return
  }

  // Waits until t's callback no longer runs on another CPU.
  func.func private @wait_callback(%t: !llvm.ptr) {
    %sp = layout.addr %t, @timer::@slot : !llvm.ptr
    llvm.call @timer_fire_wait(%sp) : (!llvm.ptr) -> ()
    return
  }

  func.func @timer_init(%t: !llvm.ptr, %fn: !llvm.ptr, %arg: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %neg = arith.constant -1 : i64
    layout.store %c0, %t, @timer::@deadline : i64, !llvm.ptr
    %fp = layout.addr %t, @timer::@fn : !llvm.ptr
    llvm.store %fn, %fp : !llvm.ptr, !llvm.ptr
    %ap = layout.addr %t, @timer::@arg : !llvm.ptr
    llvm.store %arg, %ap : !llvm.ptr, !llvm.ptr
    %sp = layout.addr %t, @timer::@slot : !llvm.ptr
    llvm.store %neg, %sp : i64, !llvm.ptr
    %cp = layout.addr %t, @timer::@cpu : !llvm.ptr
    llvm.store %c0, %cp : i64, !llvm.ptr
    return
  }

  // Queues t at `deadline` in heap h of `cpu` (lock held): (room, t is now
  // the earliest).
  func.func private @insert(%h: !llvm.ptr, %cpu: i64, %t: !llvm.ptr, %deadline: i64) -> (i1, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %room = func.call @reserve(%h) : (!llvm.ptr) -> i1
    %first = scf.if %room -> (i1) {
      %n = func.call @count(%h) : (!llvm.ptr) -> i64
      layout.store %deadline, %t, @timer::@deadline : i64, !llvm.ptr
      %cp = layout.addr %t, @timer::@cpu : !llvm.ptr
      llvm.store %cpu, %cp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      func.call @set_count(%h, %n1) : (!llvm.ptr, i64) -> ()
      func.call @sift_up(%h, %n, %deadline, %t) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
      %e0 = func.call @entry(%h, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
      %e = llvm.icmp "eq" %e0, %t : !llvm.ptr
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %room, %first : i1, i1
  }

  // Arms t (not pending) for absolute time `deadline` on this CPU, or on
  // the CPU its callback is running on (see the header).  Returns false
  // only when the heap must grow and memory is out.  Adding a pending
  // timer panics: a second heap entry would fire it twice and leave its
  // slot naming one entry, so a later cancel would remove another timer.
  func.func @timer_add(%t: !llvm.ptr, %deadline: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %m2 = arith.constant -2 : i64
    %false = arith.constant false
    %fl = native.irq_save
    %me = llvm.call @cpu_id() : () -> i64
    // A callback still running on another CPU: queue t there, re-checking
    // under that heap's lock that it still runs -- its CPU is then online
    // and has not passed timer_fire_end's CAS, which the slot written by
    // insert makes fail.
    %sp = layout.addr %t, @timer::@slot : !llvm.ptr
    %s = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %pending = arith.cmpi sge, %s, %c0 : i64
    scf.if %pending {
      %m = llvm.mlir.addressof @msg_twice : !llvm.ptr
      %fp = layout.addr %t, @timer::@fn : !llvm.ptr
      %fn = llvm.load %fp : !llvm.ptr -> !llvm.ptr
      %fi = llvm.ptrtoint %fn : !llvm.ptr to i64
      llvm.call @r0_panic(%m, %fi) : (!llvm.ptr, i64) -> ()
    }
    %running = arith.cmpi sle, %s, %m2 : i64
    %owner = arith.subi %m2, %s : i64
    %other = arith.cmpi ne, %owner, %me : i64
    %remote = arith.andi %running, %other : i1
    %far:2 = scf.if %remote -> (i1, i1) {
      %ho = func.call @heap(%owner) : (i64) -> !llvm.ptr
      llvm.call @spin_lock(%ho) : (!llvm.ptr) -> ()
      %s2 = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %still = arith.cmpi eq, %s2, %s : i64
      %q:3 = scf.if %still -> (i1, i1, i1) {
        %ins:2 = func.call @insert(%ho, %owner, %t, %deadline) : (!llvm.ptr, i64, !llvm.ptr, i64) -> (i1, i1)
        %true = arith.constant true
        scf.yield %true, %ins#0, %ins#1 : i1, i1, i1
      } else {
        scf.yield %false, %false, %false : i1, i1, i1
      }
      llvm.call @spin_unlock(%ho) : (!llvm.ptr) -> ()
      scf.if %q#2 {
        func.call @timer_kick(%owner, %deadline) : (i64, i64) -> ()
      }
      scf.yield %q#0, %q#1 : i1, i1
    } else {
      scf.yield %false, %false : i1, i1
    }
    %room = scf.if %far#0 -> (i1) {
      scf.yield %far#1 : i1
    } else {
      %h = func.call @heap(%me) : (i64) -> !llvm.ptr
      llvm.call @spin_lock(%h) : (!llvm.ptr) -> ()
      %ins:2 = func.call @insert(%h, %me, %t, %deadline) : (!llvm.ptr, i64, !llvm.ptr, i64) -> (i1, i1)
      llvm.call @spin_unlock(%h) : (!llvm.ptr) -> ()
      scf.if %ins#1 {
        func.call @arm(%h) : (!llvm.ptr) -> ()
      }
      scf.yield %ins#0 : i1
    }
    native.irq_restore %fl
    return %room : i1
  }

  // Disarms t if pending; returns true when it was removed before firing.
  // The heap is the one t's @cpu names, re-read under that heap's lock (as
  // Linux lock_timer_base re-checks the base): an add on another CPU that
  // raced with the first read moved t to another heap, whose slot index
  // must not be removed from this one.  insert writes @cpu before the slot
  // (release), so a pending slot read with acquire comes with its heap.
  func.func @timer_cancel(%t: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %fl = native.irq_save
    %cp = layout.addr %t, @timer::@cpu : !llvm.ptr
    %sp = layout.addr %t, @timer::@slot : !llvm.ptr
    %cpu0 = llvm.load %cp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %pending = scf.while (%cpu = %cpu0) : (i64) -> i64 {
      %h = func.call @heap(%cpu) : (i64) -> !llvm.ptr
      llvm.call @spin_lock(%h) : (!llvm.ptr) -> ()
      %i = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %now = llvm.load %cp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %queued = arith.cmpi sge, %i, %c0 : i64
      %here = arith.cmpi eq, %now, %cpu : i64
      %moved0 = arith.cmpi ne, %now, %cpu : i64
      %moved = arith.andi %queued, %moved0 : i1
      %take = arith.andi %queued, %here : i1
      scf.if %take {
        func.call @remove_at(%h, %i) : (!llvm.ptr, i64) -> ()
      }
      llvm.call @spin_unlock(%h) : (!llvm.ptr) -> ()
      %r = arith.extui %take : i1 to i64
      %next = arith.select %moved, %now, %r : i64
      scf.condition(%moved) %next : i64
    } do {
    ^bb0(%c: i64):
      scf.yield %c : i64
    }
    %removed = arith.cmpi ne, %pending, %c0 : i64
    // A callback running on the owner CPU may still use the timer or its
    // argument: wait until it returned, so the caller may free both.
    func.call @wait_callback(%t) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return %removed : i1
  }

  // Programs this CPU's timer for its next event, or disarms it (see
  // Tickless above).  Interrupts disabled.
  func.func private @arm(%h: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %max = arith.constant 9223372036854775807 : i64
    %flux = arith.constant -1 : i64
    %cpu = llvm.call @cpu_id() : () -> i64
    %ap = layout.addr %h, @timer_heap::@armed : !llvm.ptr
    llvm.store %flux, %ap atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    llvm.call @spin_lock(%h) : (!llvm.ptr) -> ()
    %n = func.call @count(%h) : (!llvm.ptr) -> i64
    %some = arith.cmpi ugt, %n, %c0 : i64
    %hk = scf.if %some -> (i64) {
      %k = func.call @key(%h, %c0) : (!llvm.ptr, i64) -> i64
      scf.yield %k : i64
    } else {
      scf.yield %max : i64
    }
    llvm.call @spin_unlock(%h) : (!llvm.ptr) -> ()
    %st = llvm.call @sched_tick_next(%cpu, %now) : (i64, i64) -> i64
    %ticking = arith.cmpi ne, %st, %max : i64
    %wk = scf.if %ticking -> (i64) {
      scf.yield %max : i64
    } else {
      %w = llvm.call @wheel_next_ns(%cpu, %now) : (i64, i64) -> i64
      scf.yield %w : i64
    }
    %m0 = arith.minsi %hk, %st : i64
    %next = arith.minsi %m0, %wk : i64
    %none = arith.cmpi eq, %next, %max : i64
    scf.if %none {
      llvm.call @lapic_timer_disarm() : () -> ()
    } else {
      // A halted vCPU takes the host tens of microseconds to resume, so a
      // deadline more than `slack` away fires `slack` early; the idle loop
      // then polls (interrupts on) and the re-armed exact deadline is met
      // by a running CPU.
      %d0 = arith.subi %next, %now : i64
      %slack = arith.constant 100000 : i64
      %far = arith.cmpi sgt, %d0, %slack : i64
      %early = arith.subi %d0, %slack : i64
      %d1 = arith.select %far, %early, %d0 : i64
      %c1000 = arith.constant 1000 : i64
      %d = arith.maxsi %d1, %c1000 : i64
      %vec = arith.constant 240 : i32
      llvm.call @lapic_timer_arm_ns(%vec, %d) : (i32, i64) -> ()
    }
    llvm.store %next, %ap atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // Re-arms this CPU's timer after its events changed (the scheduler's
  // tick became necessary).
  func.func @timer_rearm() {
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %h = func.call @heap(%cpu) : (i64) -> !llvm.ptr
    func.call @arm(%h) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return
  }

  // An event due at `deadline` was queued for `cpu` (see Remote insertion
  // above): re-arm here, or kick `cpu` when its armed deadline is later.
  func.func @timer_kick(%cpu: i64, %deadline: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %flux = arith.constant -1 : i64
    %fl = native.irq_save
    %me = llvm.call @cpu_id() : () -> i64
    %h = func.call @heap(%cpu) : (i64) -> !llvm.ptr
    llvm.fence seq_cst
    %armed = layout.load %h, @timer_heap::@armed atomic seq_cst : !llvm.ptr -> i64
    %influx = arith.cmpi eq, %armed, %flux : i64
    %earlier = arith.cmpi slt, %deadline, %armed : i64
    %need = arith.ori %influx, %earlier : i1
    %local = arith.cmpi eq, %cpu, %me : i64
    scf.if %need {
      scf.if %local {
        func.call @arm(%h) : (!llvm.ptr) -> ()
      } else {
        %kp = layout.addr %h, @timer_heap::@kick : !llvm.ptr
        %pair = llvm.cmpxchg %kp, %c0, %c1 acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
        %won = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
        scf.if %won {
          %apic = llvm.call @cpu_apic_id(%cpu) : (i64) -> i64
          %a32 = arith.trunci %apic : i64 to i32
          %v = layout.constant @TIMER_KICK_VECTOR
          %vec = arith.trunci %v : i64 to i32
          llvm.call @lapic_ipi(%a32, %vec) : (i32, i32) -> ()
        }
      }
    }
    native.irq_restore %fl
    return
  }

  // Timer-kick IPI: clear the flag, then re-arm from the current events.
  func.func @timer_kick_irq() {
    %c0 = arith.constant 0 : i64
    %cpu = llvm.call @cpu_id() : () -> i64
    %h = func.call @heap(%cpu) : (i64) -> !llvm.ptr
    layout.store %c0, %h, @timer_heap::@kick atomic seq_cst : i64, !llvm.ptr
    func.call @arm(%h) : (!llvm.ptr) -> ()
    return
  }

  // Earliest pending deadline on `cpu`, or INT64_MAX.
  func.func @timer_next_ns(%cpu: i64) -> i64 {
    %h = func.call @heap(%cpu) : (i64) -> !llvm.ptr
    %fl = native.irq_save
    llvm.call @spin_lock(%h) : (!llvm.ptr) -> ()
    %n = func.call @count(%h) : (!llvm.ptr) -> i64
    %c0 = arith.constant 0 : i64
    %some = arith.cmpi ugt, %n, %c0 : i64
    %r = scf.if %some -> (i64) {
      %k = func.call @key(%h, %c0) : (!llvm.ptr, i64) -> i64
      scf.yield %k : i64
    } else {
      %max = arith.constant 9223372036854775807 : i64
      scf.yield %max : i64
    }
    llvm.call @spin_unlock(%h) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return %r : i64
  }

  // Starts this CPU's tick.
  func.func @timer_cpu_start() {
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %h = func.call @heap(%cpu) : (i64) -> !llvm.ptr
    // The first array, so early adds on this CPU need no allocation.
    %max = arith.constant 9223372036854775807 : i64
    layout.store %max, %h, @timer_heap::@armed atomic seq_cst : i64, !llvm.ptr
    llvm.call @spin_lock(%h) : (!llvm.ptr) -> ()
    %ok = func.call @reserve(%h) : (!llvm.ptr) -> i1
    llvm.call @spin_unlock(%h) : (!llvm.ptr) -> ()
    func.call @arm(%h) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return
  }

  // Timer interrupt: fire expired timers, re-arm; returns how many fired.
  func.func @timer_tick_cpu(%cpu: i64) -> i64 {
    %h = func.call @heap(%cpu) : (i64) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fired = scf.while (%k = %c0) : (i64) -> i64 {
      %now = llvm.call @monotonic_ns() : () -> i64
      llvm.call @spin_lock(%h) : (!llvm.ptr) -> ()
      %n = func.call @count(%h) : (!llvm.ptr) -> i64
      %some = arith.cmpi ugt, %n, %c0 : i64
      %t = scf.if %some -> (!llvm.ptr) {
        %first = func.call @entry(%h, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
        %d = func.call @key(%h, %c0) : (!llvm.ptr, i64) -> i64
        %due = arith.cmpi sle, %d, %now : i64
        %r = scf.if %due -> (!llvm.ptr) {
          func.call @remove_at(%h, %c0) : (!llvm.ptr, i64) -> ()
          // Running: timer_cancel waits until the callback has returned.
          %spr = layout.addr %first, @timer::@slot : !llvm.ptr
          llvm.call @timer_fire_begin(%spr, %cpu) : (!llvm.ptr, i64) -> ()
          scf.yield %first : !llvm.ptr
        } else {
          %z = llvm.mlir.zero : !llvm.ptr
          scf.yield %z : !llvm.ptr
        }
        scf.yield %r : !llvm.ptr
      } else {
        %z = llvm.mlir.zero : !llvm.ptr
        scf.yield %z : !llvm.ptr
      }
      llvm.call @spin_unlock(%h) : (!llvm.ptr) -> ()
      %ti = llvm.ptrtoint %t : !llvm.ptr to i64
      %got = arith.cmpi ne, %ti, %c0 : i64
      scf.if %got {
        %fp = layout.addr %t, @timer::@fn : !llvm.ptr
        %fn = llvm.load %fp : !llvm.ptr -> !llvm.ptr
        llvm.call @trace_timer(%fn) : (!llvm.ptr) -> ()
        %ap = layout.addr %t, @timer::@arg : !llvm.ptr
        %arg = llvm.load %ap : !llvm.ptr -> !llvm.ptr
        llvm.call %fn(%arg) : !llvm.ptr, (!llvm.ptr) -> ()
        // Idle again unless the callback re-armed it.
        %spd = layout.addr %t, @timer::@slot : !llvm.ptr
        llvm.call @timer_fire_end(%spd, %cpu) : (!llvm.ptr, i64) -> ()
      }
      %k1 = arith.addi %k, %c1 : i64
      %kn = arith.select %got, %k1, %k : i64
      scf.condition(%got) %kn : i64
    } do {
    ^bb0(%k: i64):
      scf.yield %k : i64
    }
    func.call @arm(%h) : (!llvm.ptr) -> ()
    return %fired : i64
  }

  func.func private @sleep_fire(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    llvm.call @wait_wake(%w, %c0) : (!llvm.ptr, i64) -> ()
    return
  }

  // Blocks the calling task for at least `ns` nanoseconds.  True when it
  // slept on a timer; false when no timer could be armed (out of memory
  // for the heap to grow), and it yielded the CPU until the time passed.
  func.func @sleep_ns(%ns: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %wsz = layout.size @wait
    %tsz = layout.size @timer
    %w = llvm.alloca %wsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %t = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
    %fp = work.fn_addr @sleep_fire
    func.call @timer_init(%t, %fp, %w) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %now = llvm.call @monotonic_ns() : () -> i64
    %d = arith.addi %now, %ns : i64
    %ok = func.call @timer_add(%t, %d) : (!llvm.ptr, i64) -> i1
    scf.if %ok {
      %r = llvm.call @wait_block(%w) : (!llvm.ptr) -> i64
      // The callback woke us and may still be finishing on the owner CPU;
      // `t` and `w` live in this frame.
      %c = func.call @timer_cancel(%t) : (!llvm.ptr) -> i1
    } else {
      scf.while : () -> () {
        %tn = llvm.call @monotonic_ns() : () -> i64
        %early = arith.cmpi slt, %tn, %d : i64
        scf.condition(%early)
      } do {
        llvm.call @sched_yield() : () -> ()
        scf.yield
      }
    }
    return %ok : i1
  }

  // CPU hotplug (sched/hotplug.mlir): moves every timer of `from`'s heap
  // to `to`'s, from `from` with interrupts disabled (none of its callbacks
  // runs), then kicks `to` to re-arm.  Locks in CPU order.  O(n log n) for
  // n timers; a timer the target heap has no room for (out of memory)
  // stays and fires on `from`, whose LAPIC timer keeps running.
  func.func @timer_cpu_migrate(%from: i64, %to: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %hf = func.call @heap(%from) : (i64) -> !llvm.ptr
    %ht = func.call @heap(%to) : (i64) -> !llvm.ptr
    %first = arith.cmpi ult, %from, %to : i64
    %la = arith.select %first, %hf, %ht : !llvm.ptr
    %lb = arith.select %first, %ht, %hf : !llvm.ptr
    llvm.call @spin_lock(%la) : (!llvm.ptr) -> ()
    llvm.call @spin_lock(%lb) : (!llvm.ptr) -> ()
    scf.while : () -> () {
      %n = func.call @count(%hf) : (!llvm.ptr) -> i64
      %some = arith.cmpi ugt, %n, %c0 : i64
      %room = scf.if %some -> (i1) {
        %ok = func.call @reserve(%ht) : (!llvm.ptr) -> i1
        scf.yield %ok : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.if %room {
        %k = func.call @key(%hf, %c0) : (!llvm.ptr, i64) -> i64
        %t = func.call @entry(%hf, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
        func.call @remove_at(%hf, %c0) : (!llvm.ptr, i64) -> ()
        %m = func.call @count(%ht) : (!llvm.ptr) -> i64
        %m1 = arith.addi %m, %c1 : i64
        func.call @set_count(%ht, %m1) : (!llvm.ptr, i64) -> ()
        %cp = layout.addr %t, @timer::@cpu : !llvm.ptr
        llvm.store %to, %cp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        func.call @sift_up(%ht, %m, %k, %t) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
      }
      scf.condition(%room)
    } do {
      scf.yield
    }
    llvm.call @spin_unlock(%lb) : (!llvm.ptr) -> ()
    llvm.call @spin_unlock(%la) : (!llvm.ptr) -> ()
    %now = llvm.call @monotonic_ns() : () -> i64
    func.call @timer_kick(%to, %now) : (i64, i64) -> ()
    return
  }
}
