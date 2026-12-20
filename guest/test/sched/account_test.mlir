// Time accounting tests (sched/account.mlir).
//
// test_sched_irq_time: a task pinned to one CPU busy-spins 12 ms while
// four exact timers on that CPU each burn 2 ms in their (interrupt
// context) callbacks.  The CPU's interrupt time plus the host steal time
// (stolen time inside a handler is not interrupt time) must grow by at
// least 7.5 ms and the task may be charged at most the wall time less both
// plus 1 ms; charged from monotonic time it would get all 12 ms.
// test_sched_steal_time: a pinned task adds 5 ms to its own vCPU's KVM
// steal-time record (KVM adds each increase to the guest's value, so the
// injection persists) and spins 10 ms.  The CPU's accounted steal time must
// grow by at least 5 ms and the task may be charged at most the wall time
// less 5 ms plus 1 ms.  Skipped without KVM steal time.
// test_sched_run_intact: on a pinned task, a run mark checked right away
// is intact (in one of 8 tries: an interrupt may land in between); it is
// not after a timer interrupt on that CPU (the timer armed after the mark,
// the task spinning 3 ms across its 1 ms deadline), nor after a 1 ms
// sleep (a context switch), nor after a write to I/O port 0x80 (QEMU's
// dummy POST port: an exit to the VMM, after which KVM loads the vCPU
// again and advances kvm_vcpu_epoch, which must change too).  Skipped
// without KVM steal time once the first three checks passed.
// test_sched_cpu_time: across a 20 ms sleep, every CPU's busy + idle +
// interrupt + steal time (keys 9, 8, 0, 1) grows as much as monotonic time
// did between its two readings (within 200 us + 1 %: a reading of four
// keys is not one instant, and an interrupt in progress is in no bucket
// yet); a
// task pinned to the last CPU spinning 20 ms makes that CPU's busy time
// plus the interrupt and steal time inside it grow by at least 15 ms and
// its idle time by at most 2 ms.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @cpu_id() -> i64
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @sched_yield()
  llvm.func @sched_cpu_stat(i64, i64) -> i64
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @kvm_vcpu_epoch(i64) -> i64
  func.func private @sched_run_mark(!llvm.ptr)
  func.func private @sched_run_intact(!llvm.ptr) -> i1
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_skip(!llvm.ptr) -> i64
  llvm.mlir.global internal constant @m_nosteal("no KVM steal time\00")

  func.func private @spin_until(%t: i64) {
    scf.while : () -> () {
      %n = llvm.call @monotonic_ns() : () -> i64
      %more = arith.cmpi slt, %n, %t : i64
      scf.condition(%more)
    } do {
      native.pause
      scf.yield
    }
    return
  }

  // Timer callback: 2 ms of interrupt-context work.
  func.func private @burn(%unused: !llvm.ptr) {
    %ms2 = arith.constant 2000000 : i64
    %n = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %n, %ms2 : i64
    func.call @spin_until(%end) : (i64) -> ()
    return
  }

  // Host steal time accounted on `cpu` (0 without KVM steal time).
  func.func private @stolen(%cpu: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %v = llvm.call @sched_cpu_stat(%cpu, %c1) : (i64, i64) -> i64
    %r = arith.maxsi %v, %c0 : i64
    return %r : i64
  }

  // Task clock charged to the calling task so far (a yield charges it).
  func.func private @charged() -> i64 {
    llvm.call @sched_yield() : () -> ()
    %self = llvm.call @sched_current() : () -> !llvm.ptr
    %v = layout.load %self, @task::@sum_exec : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @irq_body(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %ms1 = arith.constant 1000000 : i64
    %ms2 = arith.constant 2000000 : i64
    %ms12 = arith.constant 12000000 : i64
    %need = arith.constant 7500000 : i64
    %cpu = llvm.call @cpu_id() : () -> i64
    %tsz = layout.size @timer
    %all = arith.muli %tsz, %c4 : i64
    %tms = llvm.alloca %all x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %fp = work.fn_addr @burn
    %s0 = func.call @charged() : () -> i64
    %irq0 = llvm.call @sched_cpu_stat(%cpu, %c0) : (i64, i64) -> i64
    %st0 = func.call @stolen(%cpu) : (i64) -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %armed = scf.for %k = %c0 to %c4 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %o = arith.muli %k, %tsz : i64
      %tm = llvm.getelementptr %tms[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @timer_init(%tm, %fp, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %k1 = arith.addi %k, %c1 : i64
      %off = arith.muli %k1, %ms2 : i64
      %d = arith.addi %t0, %off : i64
      %ok = llvm.call @timer_add(%tm, %d) : (!llvm.ptr, i64) -> i1
      %oi = arith.extui %ok : i1 to i64
      %a1 = arith.addi %a, %oi : i64
      scf.yield %a1 : i64
    }
    %end = arith.addi %t0, %ms12 : i64
    func.call @spin_until(%end) : (i64) -> ()
    %s1 = func.call @charged() : () -> i64
    %irq1 = llvm.call @sched_cpu_stat(%cpu, %c0) : (i64, i64) -> i64
    %st1 = func.call @stolen(%cpu) : (i64) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    scf.for %k = %c0 to %c4 step %c1 : i64 {
      %o = arith.muli %k, %tsz : i64
      %tm = llvm.getelementptr %tms[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x = llvm.call @timer_cancel(%tm) : (!llvm.ptr) -> i1
    }
    %wall = arith.subi %t1, %t0 : i64
    %dirq0 = arith.subi %irq1, %irq0 : i64
    %dst = arith.subi %st1, %st0 : i64
    %dirq = arith.addi %dirq0, %dst : i64
    %dexec = arith.subi %s1, %s0 : i64
    %armed4 = arith.cmpi eq, %armed, %c4 : i64
    %acc0 = func.call @t_expect(%c0, %armed4, %c1) : (i64, i1, i64) -> i64
    %enough = arith.cmpi sge, %dirq, %need : i64
    %c2 = arith.constant 2 : i64
    %acc1 = func.call @t_expect(%acc0, %enough, %c2) : (i64, i1, i64) -> i64
    %net = arith.subi %wall, %dirq : i64
    %lim = arith.addi %net, %ms1 : i64
    %fair = arith.cmpi sle, %dexec, %lim : i64
    %c3 = arith.constant 3 : i64
    %acc2 = func.call @t_expect(%acc1, %fair, %c3) : (i64, i1, i64) -> i64
    return %acc2 : i64
  }

  func.func @test_sched_irq_time() -> i64 {
    %c1 = arith.constant 1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %last = arith.subi %n, %c1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @irq_body(%z) interactive on %last
    %r = work.join %t
    return %r : i64
  }

  func.func private @steal_body(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ms1 = arith.constant 1000000 : i64
    %ms5 = arith.constant 5000000 : i64
    %ms10 = arith.constant 10000000 : i64
    %cpu = llvm.call @cpu_id() : () -> i64
    %st0 = llvm.call @sched_cpu_stat(%cpu, %c1) : (i64, i64) -> i64
    %none = arith.cmpi slt, %st0, %c0 : i64
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_nosteal : !llvm.ptr
      %skip = func.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skip : i64
    } else {
      %s0 = func.call @charged() : () -> i64
      %st1 = llvm.call @sched_cpu_stat(%cpu, %c1) : (i64, i64) -> i64
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %fl = native.irq_save
      %rec = work.percpu_ref @percpu::@steal
      %sp = layout.addr %rec, @steal_time::@steal : !llvm.ptr
      %o = llvm.atomicrmw add %sp, %ms5 seq_cst : !llvm.ptr, i64
      native.irq_restore %fl
      %end = arith.addi %t0, %ms10 : i64
      func.call @spin_until(%end) : (i64) -> ()
      %s1 = func.call @charged() : () -> i64
      %st2 = llvm.call @sched_cpu_stat(%cpu, %c1) : (i64, i64) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %dst = arith.subi %st2, %st1 : i64
      %enough = arith.cmpi sge, %dst, %ms5 : i64
      %acc0 = func.call @t_expect(%c0, %enough, %c1) : (i64, i1, i64) -> i64
      %wall = arith.subi %t1, %t0 : i64
      %dexec = arith.subi %s1, %s0 : i64
      %net = arith.subi %wall, %ms5 : i64
      %lim = arith.addi %net, %ms1 : i64
      %fair = arith.cmpi sle, %dexec, %lim : i64
      %c2 = arith.constant 2 : i64
      %acc1 = func.call @t_expect(%acc0, %fair, %c2) : (i64, i1, i64) -> i64
      scf.yield %acc1 : i64
    }
    return %r : i64
  }

  func.func @test_sched_steal_time() -> i64 {
    %c1 = arith.constant 1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %last = arith.subi %n, %c1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @steal_body(%z) interactive on %last
    %r = work.join %t
    return %r : i64
  }

  func.func private @nop(%unused: !llvm.ptr) {
    return
  }

  func.func private @intact_body(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %false = arith.constant false
    %true = arith.constant true
    %ms1 = arith.constant 1000000 : i64
    %ms3 = arith.constant 3000000 : i64
    %msz = layout.size @run_mark
    %m = llvm.alloca %msz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %any = scf.for %k = %c0 to %c8 step %c1 iter_args(%a = %false) -> (i1) : i64 {
      func.call @sched_run_mark(%m) : (!llvm.ptr) -> ()
      %i = func.call @sched_run_intact(%m) : (!llvm.ptr) -> i1
      %a1 = arith.ori %a, %i : i1
      scf.yield %a1 : i1
    }
    %acc0 = func.call @t_expect(%c0, %any, %c1) : (i64, i1, i64) -> i64
    // A timer interrupt on this CPU.
    %tsz = layout.size @timer
    %tm = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %fp = work.fn_addr @nop
    llvm.call @timer_init(%tm, %fp, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %d = arith.addi %t0, %ms1 : i64
    %armed = llvm.call @timer_add(%tm, %d) : (!llvm.ptr, i64) -> i1
    func.call @sched_run_mark(%m) : (!llvm.ptr) -> ()
    %end = arith.addi %t0, %ms3 : i64
    func.call @spin_until(%end) : (i64) -> ()
    %i2 = func.call @sched_run_intact(%m) : (!llvm.ptr) -> i1
    %x = llvm.call @timer_cancel(%tm) : (!llvm.ptr) -> i1
    %acc1 = func.call @t_expect(%acc0, %armed, %c2) : (i64, i1, i64) -> i64
    %n2 = arith.xori %i2, %true : i1
    %acc2 = func.call @t_expect(%acc1, %n2, %c3) : (i64, i1, i64) -> i64
    // A context switch.
    func.call @sched_run_mark(%m) : (!llvm.ptr) -> ()
    %s = llvm.call @sleep_ns(%ms1) : (i64) -> i1
    %i3 = func.call @sched_run_intact(%m) : (!llvm.ptr) -> i1
    %n3 = arith.xori %i3, %true : i1
    %acc3 = func.call @t_expect(%acc2, %n3, %c4) : (i64, i1, i64) -> i64
    // An exit to the VMM.
    %cpu = llvm.call @cpu_id() : () -> i64
    %e0 = llvm.call @kvm_vcpu_epoch(%cpu) : (i64) -> i64
    %none = arith.cmpi slt, %e0, %c0 : i64
    %failed = arith.cmpi ne, %acc3, %c0 : i64
    %stop = arith.ori %none, %failed : i1
    %r = scf.if %stop -> (i64) {
      %why = llvm.mlir.addressof @m_nosteal : !llvm.ptr
      %skip = func.call @t_skip(%why) : (!llvm.ptr) -> i64
      %res = arith.select %failed, %acc3, %skip : i64
      scf.yield %res : i64
    } else {
      %fl = native.irq_save
      func.call @sched_run_mark(%m) : (!llvm.ptr) -> ()
      %e1 = llvm.call @kvm_vcpu_epoch(%cpu) : (i64) -> i64
      %port = arith.constant 128 : i16
      %v = arith.constant 0 : i8
      native.outb %port, %v
      %e2 = llvm.call @kvm_vcpu_epoch(%cpu) : (i64) -> i64
      %i4 = func.call @sched_run_intact(%m) : (!llvm.ptr) -> i1
      native.irq_restore %fl
      %n4 = arith.xori %i4, %true : i1
      %acc4 = func.call @t_expect(%acc3, %n4, %c5) : (i64, i1, i64) -> i64
      %moved = arith.cmpi ne, %e1, %e2 : i64
      %c6 = arith.constant 6 : i64
      %acc5 = func.call @t_expect(%acc4, %moved, %c6) : (i64, i1, i64) -> i64
      scf.yield %acc5 : i64
    }
    return %r : i64
  }

  func.func @test_sched_run_intact() -> i64 {
    %c1 = arith.constant 1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %last = arith.subi %n, %c1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @intact_body(%z) interactive on %last
    %r = work.join %t
    return %r : i64
  }

  // busy + idle + interrupt + steal ns of `cpu`.
  func.func private @cpu_total(%cpu: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %b = llvm.call @sched_cpu_stat(%cpu, %c9) : (i64, i64) -> i64
    %i = llvm.call @sched_cpu_stat(%cpu, %c8) : (i64, i64) -> i64
    %q = llvm.call @sched_cpu_stat(%cpu, %c0) : (i64, i64) -> i64
    %s = func.call @stolen(%cpu) : (i64) -> i64
    %t0 = arith.addi %b, %i : i64
    %t1 = arith.addi %t0, %q : i64
    %t = arith.addi %t1, %s : i64
    return %t : i64
  }

  func.func @test_sched_cpu_time() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c100 = arith.constant 100 : i64
    %tol = arith.constant 200000 : i64
    %ms20 = arith.constant 20000000 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %four = arith.muli %n, %c4 : i64
    // Per CPU: monotonic before and after its first reading, the reading,
    // then the same again after the sleep.
    %rec = llvm.alloca %four x i64 : (i64) -> !llvm.ptr
    scf.for %cpu = %c0 to %n step %c1 : i64 {
      %a = llvm.call @monotonic_ns() : () -> i64
      %v = func.call @cpu_total(%cpu) : (i64) -> i64
      %b = llvm.call @monotonic_ns() : () -> i64
      %o = arith.muli %cpu, %c4 : i64
      %p0 = llvm.getelementptr %rec[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %p2 = llvm.getelementptr %p0[2] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %a, %p0 : i64, !llvm.ptr
      llvm.store %v, %p1 : i64, !llvm.ptr
      llvm.store %b, %p2 : i64, !llvm.ptr
    }
    %s = llvm.call @sleep_ns(%ms20) : (i64) -> i1
    %acc = scf.for %cpu = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %a1 = llvm.call @monotonic_ns() : () -> i64
      %v1 = func.call @cpu_total(%cpu) : (i64) -> i64
      %b1 = llvm.call @monotonic_ns() : () -> i64
      %o = arith.muli %cpu, %c4 : i64
      %p0 = llvm.getelementptr %rec[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %p2 = llvm.getelementptr %p0[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %a0 = llvm.load %p0 : !llvm.ptr -> i64
      %v0 = llvm.load %p1 : !llvm.ptr -> i64
      %b0 = llvm.load %p2 : !llvm.ptr -> i64
      %grew = arith.subi %v1, %v0 : i64
      %lo0 = arith.subi %a1, %b0 : i64
      %hi0 = arith.subi %b1, %a0 : i64
      %slack0 = arith.divui %hi0, %c100 : i64
      %slack = arith.addi %slack0, %tol : i64
      %lo = arith.subi %lo0, %slack : i64
      %hi = arith.addi %hi0, %slack : i64
      %ge = arith.cmpi sge, %grew, %lo : i64
      %le = arith.cmpi sle, %grew, %hi : i64
      %x0 = func.call @t_expect(%e, %ge, %c1) : (i64, i1, i64) -> i64
      %x1 = func.call @t_expect(%x0, %le, %c2) : (i64, i1, i64) -> i64
      scf.yield %x1 : i64
    }
    %last = arith.subi %n, %c1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @busy_body(%z) interactive on %last
    %r = work.join %t
    // The first failure: the readings' (1, 2), else the spinner's (10, 11).
    %clean = arith.cmpi eq, %acc, %c0 : i64
    %res = arith.select %clean, %r, %acc : i64
    return %res : i64
  }

  // On a pinned CPU: 20 ms of spinning is busy time, not idle time.
  func.func private @busy_body(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %ms2 = arith.constant 2000000 : i64
    %ms15 = arith.constant 15000000 : i64
    %ms20 = arith.constant 20000000 : i64
    %cpu = llvm.call @cpu_id() : () -> i64
    %b0 = llvm.call @sched_cpu_stat(%cpu, %c9) : (i64, i64) -> i64
    %i0 = llvm.call @sched_cpu_stat(%cpu, %c8) : (i64, i64) -> i64
    %q0 = llvm.call @sched_cpu_stat(%cpu, %c0) : (i64, i64) -> i64
    %s0 = func.call @stolen(%cpu) : (i64) -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %t0, %ms20 : i64
    func.call @spin_until(%end) : (i64) -> ()
    %b1 = llvm.call @sched_cpu_stat(%cpu, %c9) : (i64, i64) -> i64
    %i1 = llvm.call @sched_cpu_stat(%cpu, %c8) : (i64, i64) -> i64
    %q1 = llvm.call @sched_cpu_stat(%cpu, %c0) : (i64, i64) -> i64
    %s1 = func.call @stolen(%cpu) : (i64) -> i64
    // Interrupt and host steal time inside the spin are not busy time.
    %dq = arith.subi %q1, %q0 : i64
    %ds = arith.subi %s1, %s0 : i64
    %dqs = arith.addi %dq, %ds : i64
    %db0 = arith.subi %b1, %b0 : i64
    %db = arith.addi %db0, %dqs : i64
    %di = arith.subi %i1, %i0 : i64
    %busy = arith.cmpi sge, %db, %ms15 : i64
    %idle = arith.cmpi sle, %di, %ms2 : i64
    %a0 = func.call @t_expect(%c0, %busy, %c10) : (i64, i1, i64) -> i64
    %a1 = func.call @t_expect(%a0, %idle, %c11) : (i64, i1, i64) -> i64
    return %a1 : i64
  }
}
