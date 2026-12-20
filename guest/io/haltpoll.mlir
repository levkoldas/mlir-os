// Guest-side halt polling coordinated with KVM host halt polling and with
// virtqueue completion polling (spec §8.3, §39.7).
//
// A halted vCPU costs the host tens of microseconds to wake, so a short
// poll before halting saves latency when the wake-up comes soon; but the
// guest and the host must not both spin for the same event.  When KVM
// offers KVM_FEATURE_POLL_CONTROL (CPUID 0x40000001 EAX bit 12) every CPU,
// the first time it goes idle, writes 0 to MSR_KVM_POLL_CONTROL
// (0x4b564d05, bit 0 = host halt polling): the host stops halt-polling
// that vCPU and the guest polls instead, with an adaptive window (Linux
// drivers/cpuidle/cpuidle-haltpoll.c and its haltpoll governor; Linux
// arch/x86/kernel/kvm.c kvm_disable_host_haltpoll).  Without the feature
// the guest never polls here and halts at once, leaving halt polling to
// the host.
//
// Window (haltpoll_window_next, the governor's adjust_poll_limit): an idle
// period of block_ns (poll plus halt, until the wake-up) grows the window
// when block_ns lies in (window, HALTPOLL_MAX_NS]: doubled, at least
// HALTPOLL_GROW_START_NS, at most HALTPOLL_MAX_NS (polling a little longer
// would have caught the wake-up); a period longer than HALTPOLL_MAX_NS
// halves it, to 0 below the grow start (polling is wasted on long sleeps);
// a wake-up inside the window leaves it.  The window starts at 0.
//
// Coordination with device polling (haltpoll_poll_window): a virtqueue
// poll round (io/virtio.mlir poll_round) reports its polling time with
// haltpoll_note_poll.  An idle period starting within the current window
// of the end of such a round polls only for what is left of the window
// after the round's polling time: the CPU has just polled for the
// completions that would wake it, so it does not poll for them again.
//
// Polling runs with interrupts enabled and no PAUSE (KVM pause-loop
// exiting would deschedule the vCPU) and stops at a reschedule request
// (the flag every wake-up of this CPU sets before its IPI); then, with
// interrupts disabled, the request is checked once more and the CPU halts
// with sti;hlt, so no wake-up is lost.
//
//   haltpoll_note_poll(cpu, ns)     a device poll round on cpu just ended,
//       having polled for ns
//   haltpoll_window_next(window, block_ns) -> next window
//   haltpoll_poll_window(window, since_ns, dev_ns) -> poll time of this
//       idle period: since_ns after a device round that polled dev_ns
//
// Per-CPU state: `layout.struct @haltpoll_cpu` (guest/layout/haltpoll.mlir),
// HALTPOLL_CPUS records.  Cost: O(1) per idle period besides the poll
// (at most HALTPOLL_MAX_NS); one CPUID pair and one WRMSR per CPU, once.
module {
  // HALTPOLL_CPUS @haltpoll_cpu records of 64 bytes.
  llvm.mlir.global internal @hp_cpus(dense<0> : tensor<2048xi64>) {alignment = 64 : i64} : !llvm.array<2048 x i64>
  llvm.func @monotonic_ns() -> i64
  func.func private @sched_need_resched_ptr() -> !llvm.ptr

  func.func private @hp_at(%cpu: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @hp_cpus : !llvm.ptr
    %sz = layout.size @haltpoll_cpu
    %o = arith.muli %cpu, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Next guest poll window after an idle period of `block` ns (header).
  func.func @haltpoll_window_next(%limit: i64, %block: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %max = layout.constant @HALTPOLL_MAX_NS
    %start = layout.constant @HALTPOLL_GROW_START_NS
    %above = arith.cmpi ugt, %block, %limit : i64
    %within = arith.cmpi ule, %block, %max : i64
    %grow = arith.andi %above, %within : i1
    %g0 = arith.muli %limit, %c2 : i64
    %g1 = arith.maxui %g0, %start : i64
    %g = arith.minui %g1, %max : i64
    %shrink = arith.cmpi ugt, %block, %max : i64
    %s0 = arith.divui %limit, %c2 : i64
    %low = arith.cmpi ult, %s0, %start : i64
    %s = arith.select %low, %c0, %s0 : i64
    %k = arith.select %shrink, %s, %limit : i64
    %r = arith.select %grow, %g, %k : i64
    return %r : i64
  }

  // Poll time of an idle period starting `since` ns after a device poll
  // round that polled `dev` ns (header): the window less the round's
  // polling when the round ended within the window, else the window.
  func.func @haltpoll_poll_window(%limit: i64, %since: i64, %dev: i64) -> i64 {
    %recent = arith.cmpi ult, %since, %limit : i64
    %credit = arith.minui %dev, %limit : i64
    %left = arith.subi %limit, %credit : i64
    %r = arith.select %recent, %left, %limit : i64
    return %r : i64
  }

  func.func @haltpoll_note_poll(%cpu: i64, %ns: i64) {
    %rec = func.call @hp_at(%cpu) : (i64) -> !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    layout.store %ns, %rec, @haltpoll_cpu::@dev_ns : i64, !llvm.ptr
    layout.store %now, %rec, @haltpoll_cpu::@dev_end : i64, !llvm.ptr
    return
  }

  // KVM_FEATURE_POLL_CONTROL: the KVM leaves (0x40000000: maximum leaf)
  // reach 0x40000001 and its EAX has bit 12.
  func.func private @poll_control() -> i1 {
    %kleaf = arith.constant 1073741824 : i32
    %kfeat = arith.constant 1073741825 : i32
    %z = arith.constant 0 : i32
    %bit = arith.constant 4096 : i32
    %maxk, %b0, %c0, %d0 = native.cpuid %kleaf, %z
    %haskvm = arith.cmpi uge, %maxk, %kfeat : i32
    %r = scf.if %haskvm -> (i1) {
      %a, %b, %c, %d = native.cpuid %kfeat, %z
      %f = arith.andi %a, %bit : i32
      %on = arith.cmpi ne, %f, %z : i32
      scf.yield %on : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // Sets this CPU up on its first idle period: with the feature the host
  // stops halt-polling it (MSR_KVM_POLL_CONTROL = 0) and the guest polls.
  func.func private @hp_mode(%rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m0 = layout.load %rec, @haltpoll_cpu::@mode : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %m0, %c0 : i64
    %m = scf.if %fresh -> (i64) {
      %has = func.call @poll_control() : () -> i1
      scf.if %has {
        %msr64 = layout.constant @MSR_KVM_POLL_CONTROL
        %msr = arith.trunci %msr64 : i64 to i32
        native.wrmsr %msr, %c0
      }
      %x = arith.select %has, %c1, %c2 : i64
      layout.store %x, %rec, @haltpoll_cpu::@mode : i64, !llvm.ptr
      scf.yield %x : i64
    } else {
      scf.yield %m0 : i64
    }
    return %m : i64
  }

  // The idle CPU's wait for a wake-up (header).  Interrupts disabled on
  // entry and on return; the caller found no work with them disabled.
  func.func @haltpoll_idle(%cpu: i64, %first: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %rec = func.call @hp_at(%cpu) : (i64) -> !llvm.ptr
    %mode = func.call @hp_mode(%rec) : (!llvm.ptr) -> i64
    %nrp = func.call @sched_need_resched_ptr() : () -> !llvm.ptr
    %enabled = arith.cmpi eq, %mode, %c1 : i64
    %poll_here = arith.andi %enabled, %first : i1
    scf.if %poll_here {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %limit = layout.load %rec, @haltpoll_cpu::@limit : !llvm.ptr -> i64
      %dend = layout.load %rec, @haltpoll_cpu::@dev_end : !llvm.ptr -> i64
      %dns = layout.load %rec, @haltpoll_cpu::@dev_ns : !llvm.ptr -> i64
      %since = arith.subi %t0, %dend : i64
      %win = func.call @haltpoll_poll_window(%limit, %since, %dns) : (i64, i64, i64) -> i64
      %poll = arith.cmpi ne, %win, %c0 : i64
      %hit = scf.if %poll -> (i1) {
        %end = arith.addi %t0, %win : i64
        native.sti
        scf.while : () -> () {
          %r = llvm.load %nrp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
          %t = llvm.call @monotonic_ns() : () -> i64
          %quiet = arith.cmpi eq, %r, %c0 : i64
          %before = arith.cmpi slt, %t, %end : i64
          %go = arith.andi %quiet, %before : i1
          scf.condition(%go)
        } do {
          scf.yield
        }
        native.cli
        %r = llvm.load %nrp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %woke = arith.cmpi ne, %r, %c0 : i64
        scf.yield %woke : i1
      } else {
        scf.yield %false : i1
      }
      scf.if %hit {
      } else {
        native.sti_hlt
        native.cli
      }
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %block = arith.subi %t1, %t0 : i64
      %next = func.call @haltpoll_window_next(%limit, %block) : (i64, i64) -> i64
      layout.store %next, %rec, @haltpoll_cpu::@limit : i64, !llvm.ptr
    } else {
      native.sti_hlt
      native.cli
    }
    return
  }
}
