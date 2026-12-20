// Host steal accounting for the timing tests (spec 20.5: steal time is
// what the KVM host takes from a vCPU; a deadline is a target in guest
// time, not a guarantee that the host runs the vCPU before it).  A timing
// test that measures wall time measures the host too: a vCPU the host
// keeps runnable but not running fires no timer, runs no task and wakes
// no other CPU.  These helpers give the tests the time the host took from
// the vCPUs over a measured interval, so each test judges what the guest
// did with the time it had:
// - latency tests subtract the steal of the vCPUs on the measured path
//   (steal only: interrupt time on that path is the guest's own cost, the
//   timer interrupt that fires a timer, say);
// - throughput tests compare CPU time (task clock: monotonic less
//   interrupt and steal time, sched/account.mlir) with what each CPU had
//   left after steal and interrupts.
// KVM publishes a vCPU's steal time when that vCPU next enters the guest
// (record_steal_time on the KVM_REQ_STEAL_UPDATE of vcpu_load), so a
// reading of another CPU is current only if that CPU ran since the
// interval of interest; t_publish makes every CPU run once.
//
//   t_steal_ns(cpu) -> ns              steal so far (0 without KVM steal)
//   t_lost_ns(cpu) -> ns               steal + interrupt time so far
//   t_snap(buf, irq)                   every CPU's t_steal_ns (irq false)
//                                      or t_lost_ns (true) into buf
//                                      (MAX_CPUS words)
//   t_since(buf, cpu, irq) -> ns       the same less its value in buf
//   t_since_sum(buf, irq) -> ns        sum of t_since over the CPUs
//   t_since_max(buf, irq) -> ns        the largest t_since of a CPU
//   t_publish()                        a pinned no-op task joined on every
//                                      online CPU, so each vCPU's steal is
//                                      current
//   t_late_reset()                     starts the per-CPU lateness chains
//   t_late_net(due) -> ns              timer callbacks (interrupts off, on
//                                      the timer's CPU): now - due less the
//                                      steal this CPU accrued after `due`
//                                      (bounded from above, below)
//   t_late_stolen(due, now) -> ns      that bound itself, for a callback
//                                      at `now` whose chain position is
//                                      `due` (a wheel timer's expiry tick)
//   t_late_steal() -> ns               the largest steal t_late_stolen
//                                      subtracted since t_late_reset
//
// Lateness chain (t_late_net).  The steal accrued after a past instant
// `due` cannot be read later, but the steal counter is monotone and the
// callbacks on one CPU run in deadline order (a timer heap or a timing
// wheel), so per CPU the chain keeps (t, s, c): the time and steal
// reading of the previous callback and the steal c it attributed to the
// interval after its own deadline.  For a callback at time now with steal
// reading S:
//   steal after due <= (S - s) + (due < t ? c : 0)
// since the previous deadline was no later than `due` (deadline order) and
// steal is monotone.  The bound over-counts only steal between the
// previous callback and `due` that ended before `due`; a halted vCPU
// accrues none (it is not runnable), so between timers of an idle CPU the
// bound is tight.  O(1) per call, O(CPUs) per reset.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @kvm_steal_ns(i64) -> i64
  llvm.func @sched_cpu_stat(i64, i64) -> i64
  llvm.func @sched_cpu_online(i64) -> i1
  llvm.func @sched_spawn_on(!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
  llvm.func @sched_join(!llvm.ptr) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @cpu_id() -> i64

  // Lateness chains: per CPU (t, s, c) as in the header, and the largest
  // steal subtracted.
  llvm.mlir.global internal @chain_t(dense<0> : tensor<64xi64>) {alignment = 64 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global internal @chain_s(dense<0> : tensor<64xi64>) {alignment = 64 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global internal @chain_c(dense<0> : tensor<64xi64>) {alignment = 64 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global internal @chain_max(0 : i64) {alignment = 8 : i64} : i64

  func.func private @cpus() -> i64 {
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %mx = layout.constant @MAX_CPUS
    %r = arith.minui %n, %mx : i64
    return %r : i64
  }

  func.func @t_steal_ns(%cpu: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %v = llvm.call @kvm_steal_ns(%cpu) : (i64) -> i64
    %r = arith.maxsi %v, %c0 : i64
    return %r : i64
  }

  func.func @t_lost_ns(%cpu: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %s = func.call @t_steal_ns(%cpu) : (i64) -> i64
    %irq0 = llvm.call @sched_cpu_stat(%cpu, %c0) : (i64, i64) -> i64
    %irq = arith.maxsi %irq0, %c0 : i64
    %r = arith.addi %s, %irq : i64
    return %r : i64
  }

  func.func private @read(%cpu: i64, %irq: i1) -> i64 {
    %r = scf.if %irq -> (i64) {
      %v = func.call @t_lost_ns(%cpu) : (i64) -> i64
      scf.yield %v : i64
    } else {
      %v = func.call @t_steal_ns(%cpu) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @t_snap(%buf: !llvm.ptr, %irq: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = func.call @cpus() : () -> i64
    scf.for %c = %c0 to %n step %c1 : i64 {
      %v = func.call @read(%c, %irq) : (i64, i1) -> i64
      %p = llvm.getelementptr %buf[%c] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %p : i64, !llvm.ptr
    }
    return
  }

  func.func @t_since(%buf: !llvm.ptr, %cpu: i64, %irq: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %v = func.call @read(%cpu, %irq) : (i64, i1) -> i64
    %p = llvm.getelementptr %buf[%cpu] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %b = llvm.load %p : !llvm.ptr -> i64
    %d = arith.subi %v, %b : i64
    %r = arith.maxsi %d, %c0 : i64
    return %r : i64
  }

  func.func @t_since_sum(%buf: !llvm.ptr, %irq: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = func.call @cpus() : () -> i64
    %s = scf.for %c = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %d = func.call @t_since(%buf, %c, %irq) : (!llvm.ptr, i64, i1) -> i64
      %a1 = arith.addi %a, %d : i64
      scf.yield %a1 : i64
    }
    return %s : i64
  }

  func.func @t_since_max(%buf: !llvm.ptr, %irq: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = func.call @cpus() : () -> i64
    %s = scf.for %c = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %d = func.call @t_since(%buf, %c, %irq) : (!llvm.ptr, i64, i1) -> i64
      %a1 = arith.maxsi %a, %d : i64
      scf.yield %a1 : i64
    }
    return %s : i64
  }

  func.func private @noop(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    return %c0 : i64
  }

  func.func @t_publish() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %fp = work.fn_addr @noop
    %interactive = arith.constant 0 : i32
    %n = func.call @cpus() : () -> i64
    scf.for %c = %c0 to %n step %c1 : i64 {
      %on = llvm.call @sched_cpu_online(%c) : (i64) -> i1
      scf.if %on {
        %t = llvm.call @sched_spawn_on(%fp, %z, %interactive, %c) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
        %got = llvm.icmp "ne" %t, %z : !llvm.ptr
        scf.if %got {
          %r = llvm.call @sched_join(%t) : (!llvm.ptr) -> i64
        }
      }
    }
    return
  }

  func.func private @slot(%g: !llvm.ptr, %cpu: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %g[%cpu] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  func.func @t_late_reset() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %gt = llvm.mlir.addressof @chain_t : !llvm.ptr
    %gs = llvm.mlir.addressof @chain_s : !llvm.ptr
    %gc = llvm.mlir.addressof @chain_c : !llvm.ptr
    %gm = llvm.mlir.addressof @chain_max : !llvm.ptr
    %n = func.call @cpus() : () -> i64
    %now = llvm.call @monotonic_ns() : () -> i64
    scf.for %c = %c0 to %n step %c1 : i64 {
      %s = func.call @t_steal_ns(%c) : (i64) -> i64
      %pt = func.call @slot(%gt, %c) : (!llvm.ptr, i64) -> !llvm.ptr
      %ps = func.call @slot(%gs, %c) : (!llvm.ptr, i64) -> !llvm.ptr
      %pc = func.call @slot(%gc, %c) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %now, %pt atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.store %s, %ps atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.store %c0, %pc atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    llvm.store %c0, %gm atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func @t_late_net(%due: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %stolen = func.call @t_late_stolen(%due, %now) : (i64, i64) -> i64
    // Steal before `due` is not lateness: the net never drops below 0
    // when the raw lateness is positive, and an early fire stays early.
    %late = arith.subi %now, %due : i64
    %net0 = arith.subi %late, %stolen : i64
    %floor = arith.minsi %late, %c0 : i64
    %net = arith.maxsi %net0, %floor : i64
    return %net : i64
  }

  func.func @t_late_stolen(%due: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cpu = llvm.call @cpu_id() : () -> i64
    %st = func.call @t_steal_ns(%cpu) : (i64) -> i64
    %gt = llvm.mlir.addressof @chain_t : !llvm.ptr
    %gs = llvm.mlir.addressof @chain_s : !llvm.ptr
    %gc = llvm.mlir.addressof @chain_c : !llvm.ptr
    %gm = llvm.mlir.addressof @chain_max : !llvm.ptr
    %pt = func.call @slot(%gt, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
    %ps = func.call @slot(%gs, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
    %pc = func.call @slot(%gc, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = llvm.load %pt atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %s = llvm.load %ps atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %c = llvm.load %pc atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %d0 = arith.subi %st, %s : i64
    %d = arith.maxsi %d0, %c0 : i64
    %after = arith.cmpi slt, %due, %t : i64
    %carry = arith.select %after, %c, %c0 : i64
    %stolen = arith.addi %d, %carry : i64
    llvm.store %now, %pt atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.store %st, %ps atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.store %stolen, %pc atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %o = llvm.atomicrmw max %gm, %stolen monotonic : !llvm.ptr, i64
    return %stolen : i64
  }

  func.func @t_late_steal() -> i64 {
    %gm = llvm.mlir.addressof @chain_max : !llvm.ptr
    %v = llvm.load %gm atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
}
