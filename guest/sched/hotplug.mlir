// CPU online/offline (spec 22.1 "direct native functions for CPU online
// state", 22.4 "CPU removal drains local tasks, transfers timers and queue
// affinity, and moves allocator caches").
//
// Online CPUs: a bitset (lib/container/bitset, atomic; @online_mask); an
// application processor sets its bit when it enters its idle loop
// (sched_idle), the boot CPU first thing in system_init, since boot code
// spawns tasks pinned to it before its idle loop runs.  The
// scheduler's victim and placement loops use sched_victim, the steal order
// (sched/topology.mlir) with offline CPUs skipped, so no work is pushed,
// stolen or placed there; sched_spawn_on to an offline CPU fails.
//
// Offline (sched_cpu_offline, task context, serialised by a mutex,
// sync/mutex.mlir): a stopper task pinned to the CPU runs there with
// interrupts disabled and
//  1. clears the CPU's bit under its run-queue lock: every enqueue checks
//     the bit under that lock (sched_wake redirects a task whose last CPU
//     is offline to the waker's CPU, unpinning it), so after this point
//     nothing new arrives;
//  2. runs its deque items (tasks are placed on online CPUs at once) and
//     moves every queued task (EDF and EEVDF; a task pinned here is
//     unpinned) to the online CPUs in turn through sched_place
//     (sched/task.mlir), each keeping its lag relative to its new queue's
//     average, and kicks them;
//  3. moves its exact timers (sched/timer.mlir timer_cpu_migrate) and
//     wheel timers (sched/wheel.mlir wheel_cpu_migrate) to the next online
//     CPU, which is kicked to re-arm;
//  4. returns its allocator caches: its free stacks, slab magazines and
//     page cache, and scans its hazard-pointer retire list.
// When the stopper exits the CPU idles: an offline CPU neither steals nor
// polls other deques, its tick stops after the housekeeping ticks, and it
// halts in an RCU extended quiescent state, so grace periods never wait
// for it.  Then, back in the caller's task, every virtio MSI-X entry on the
// CPU moves to the next online CPU with the queues it serves
// (io/virtio.mlir virtio_cpu_offline, vq_set_owner); a configuration-only
// entry stays (its rare interrupt runs on the halted CPU, which wakes
// tasks onto online CPUs: a task woken or spawned there is placed on an
// online CPU, never on its deque or run queue).  Online
// (sched_cpu_online_up): set the bit and send the reschedule IPI; the
// CPU's idle loop resumes stealing.
// Costs: offline O(queued tasks * log n + timers * log m); online O(1).
//
//   sched_cpu_online(cpu) -> i1            sched_online_count() -> n
//   sched_victim(me, i) -> cpu | -1        i-th online CPU me searches
//   sched_cpu_offline(cpu) -> 0 | -EINVAL | -EBUSY (last online CPU)
//   sched_cpu_online_up(cpu) -> 0 | -EINVAL
module {
  llvm.mlir.global external @cpu_count() : i64
  // Online CPUs, a lib/container/bitset of 256 bits.
  llvm.mlir.global internal @online_mask(dense<0> : tensor<4xi64>) {alignment = 64 : i64} : !llvm.array<4 x i64>
  // Serialises offline and online operations (@mutex; zero is unlocked).
  llvm.mlir.global internal @hotplug_lock(dense<0> : tensor<7xi64>) {alignment = 16 : i64} : !llvm.array<7 x i64>
  llvm.mlir.global internal constant @msg_down("hotplug: cpu \00")
  llvm.mlir.global internal constant @msg_off(" offline, moved \00")
  llvm.mlir.global internal constant @msg_tasks(" tasks\0A\00")
  llvm.func @bset_set(!llvm.ptr, i64) -> i64
  llvm.func @bset_clear(!llvm.ptr, i64) -> i64
  llvm.func @bset_test(!llvm.ptr, i64) -> i64
  llvm.func @bset_count(!llvm.ptr) -> i64
  llvm.func @cpu_id() -> i64
  llvm.func @steal_order(i64, i64) -> i64
  llvm.func @ticket_lock(!llvm.ptr)
  llvm.func @ticket_unlock(!llvm.ptr)
  llvm.func @mutex_lock(!llvm.ptr)
  llvm.func @mutex_unlock(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @deque_take(!llvm.ptr) -> i64
  llvm.func @timer_cpu_migrate(i64, i64)
  llvm.func @wheel_cpu_migrate(i64, i64)
  llvm.func @slab_reclaim()
  llvm.func @page_cache_drain()
  llvm.func @hp_reclaim() -> i64
  llvm.func @sched_spawn_stopper(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sched_join(!llvm.ptr) -> i64
  llvm.func @sched_kick(i64)
  llvm.func @virtio_cpu_offline(i64, i64)
  func.func private @sched_rq(i64) -> !llvm.ptr
  func.func private @sched_dq(i64) -> !llvm.ptr
  func.func private @sched_dq_settle(i64)
  func.func private @sched_pick_next(!llvm.ptr) -> !llvm.ptr
  func.func private @sched_lag_out(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @sched_place(!llvm.ptr, i64, i1)
  func.func private @sched_run_item(i64)
  func.func private @sched_stack_drain(i64)

  func.func @sched_cpu_online(%cpu: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @online_mask : !llvm.ptr
    %b = llvm.call @bset_test(%g, %cpu) : (!llvm.ptr, i64) -> i64
    %on = arith.cmpi eq, %b, %c1 : i64
    return %on : i1
  }

  func.func @sched_online_count() -> i64 {
    %g = llvm.mlir.addressof @online_mask : !llvm.ptr
    %n = llvm.call @bset_count(%g) : (!llvm.ptr) -> i64
    return %n : i64
  }

  // This CPU enters its idle loop: online.
  func.func @sched_cpu_up_self() {
    %cpu = llvm.call @cpu_id() : () -> i64
    %g = llvm.mlir.addressof @online_mask : !llvm.ptr
    %o = llvm.call @bset_set(%g, %cpu) : (!llvm.ptr, i64) -> i64
    return
  }

  func.func @sched_victim(%me: i64, %i: i64) -> i64 {
    %neg = arith.constant -1 : i64
    %v = llvm.call @steal_order(%me, %i) : (i64, i64) -> i64
    %valid = arith.cmpi ne, %v, %neg : i64
    %r = scf.if %valid -> (i64) {
      %on = func.call @sched_cpu_online(%v) : (i64) -> i1
      %x = arith.select %on, %v, %neg : i64
      scf.yield %x : i64
    } else {
      scf.yield %neg : i64
    }
    return %r : i64
  }

  // The first online CPU after `cpu` in id order (cpu itself if alone).
  func.func private @next_online(%cpu: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %r = scf.for %k = %c1 to %n step %c1 iter_args(%f = %cpu) -> (i64) : i64 {
      %have = arith.cmpi ne, %f, %cpu : i64
      %v = scf.if %have -> (i64) {
        scf.yield %f : i64
      } else {
        %s = arith.addi %cpu, %k : i64
        %c = arith.remui %s, %n : i64
        %on = func.call @sched_cpu_online(%c) : (i64) -> i1
        %x = arith.select %on, %c, %f : i64
        scf.yield %x : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Where a wake-up goes when `cpu` is offline: this CPU when it is
  // online, else the next online one.
  func.func @sched_fallback_cpu(%cpu: i64) -> i64 {
    %me = llvm.call @cpu_id() : () -> i64
    %on = func.call @sched_cpu_online(%me) : (i64) -> i1
    %r = scf.if %on -> (i64) {
      scf.yield %me : i64
    } else {
      %n = func.call @next_online(%cpu) : (i64) -> i64
      scf.yield %n : i64
    }
    return %r : i64
  }

  // The stopper: runs on the CPU going offline (see the header).
  func.func private @cpu_down(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %me = llvm.ptrtoint %arg : !llvm.ptr to i64
    %fl = native.irq_save
    %rq = func.call @sched_rq(%me) : (i64) -> !llvm.ptr
    %g = llvm.mlir.addressof @online_mask : !llvm.ptr
    llvm.call @ticket_lock(%rq) : (!llvm.ptr) -> ()
    %o = llvm.call @bset_clear(%g, %me) : (!llvm.ptr, i64) -> i64
    llvm.call @ticket_unlock(%rq) : (!llvm.ptr) -> ()
    // Deque items into this queue first (frames to this CPU's executors,
    // which are tasks and move with the rest).
    %q = func.call @sched_dq(%me) : (i64) -> !llvm.ptr
    scf.while : () -> () {
      %x = llvm.call @deque_take(%q) : (!llvm.ptr) -> i64
      %got = arith.cmpi ne, %x, %c0 : i64
      scf.if %got {
        func.call @sched_run_item(%x) : (i64) -> ()
      }
      scf.condition(%got)
    } do {
      scf.yield
    }
    // Nothing is left to steal here (sched/distribute.mlir per-node work).
    func.call @sched_dq_settle(%me) : (i64) -> ()
    // Every queued task, to the online CPUs in turn.
    %moved:2 = scf.while (%n = %c0, %dst0 = %me) : (i64, i64) -> (i64, i64) {
      llvm.call @ticket_lock(%rq) : (!llvm.ptr) -> ()
      %t = func.call @sched_pick_next(%rq) : (!llvm.ptr) -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %got = llvm.icmp "ne" %t, %z : !llvm.ptr
      scf.if %got {
        // Picked, so off the queue: its lag against what remains (the
        // stopper running here is no competitor).
        %nocur = llvm.mlir.zero : !llvm.ptr
        %l = func.call @sched_lag_out(%rq, %nocur, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        layout.store %l, %t, @task::@vruntime : i64, !llvm.ptr
      }
      llvm.call @ticket_unlock(%rq) : (!llvm.ptr) -> ()
      %dst = func.call @next_online(%dst0) : (i64) -> i64
      scf.if %got {
        %kick = arith.constant true
        func.call @sched_place(%t, %dst, %kick) : (!llvm.ptr, i64, i1) -> ()
      }
      %c1 = arith.constant 1 : i64
      %n1 = arith.addi %n, %c1 : i64
      %nn = arith.select %got, %n1, %n : i64
      scf.condition(%got) %nn, %dst : i64, i64
    } do {
    ^bb0(%n: i64, %d: i64):
      scf.yield %n, %d : i64, i64
    }
    %to = func.call @next_online(%me) : (i64) -> i64
    llvm.call @timer_cpu_migrate(%me, %to) : (i64, i64) -> ()
    llvm.call @wheel_cpu_migrate(%me, %to) : (i64, i64) -> ()
    func.call @sched_stack_drain(%me) : (i64) -> ()
    llvm.call @slab_reclaim() : () -> ()
    llvm.call @page_cache_drain() : () -> ()
    %f = llvm.call @hp_reclaim() : () -> i64
    native.irq_restore %fl
    %m0 = llvm.mlir.addressof @msg_down : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%me) : (i64) -> ()
    %m1 = llvm.mlir.addressof @msg_off : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%moved#0) : (i64) -> ()
    %m2 = llvm.mlir.addressof @msg_tasks : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  func.func @sched_cpu_offline(%cpu: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %ebusy = arith.constant -16 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %bad = arith.cmpi uge, %cpu, %n : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %lk = llvm.mlir.addressof @hotplug_lock : !llvm.ptr
      llvm.call @mutex_lock(%lk) : (!llvm.ptr) -> ()
      %on = func.call @sched_cpu_online(%cpu) : (i64) -> i1
      %cnt = func.call @sched_online_count() : () -> i64
      %last = arith.cmpi sle, %cnt, %c1 : i64
      %v = scf.if %on -> (i64) {
        %v2 = scf.if %last -> (i64) {
          scf.yield %ebusy : i64
        } else {
          %fp = work.fn_addr @cpu_down
          %a = llvm.inttoptr %cpu : i64 to !llvm.ptr
          %t = llvm.call @sched_spawn_stopper(%fp, %a, %cpu) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %z = llvm.mlir.zero : !llvm.ptr
          %oom = llvm.icmp "eq" %t, %z : !llvm.ptr
          %v3 = scf.if %oom -> (i64) {
            %enomem = arith.constant -12 : i64
            scf.yield %enomem : i64
          } else {
            %x = llvm.call @sched_join(%t) : (!llvm.ptr) -> i64
            // Queue affinity: device vectors on the CPU move too.
            %to = func.call @next_online(%cpu) : (i64) -> i64
            llvm.call @virtio_cpu_offline(%cpu, %to) : (i64, i64) -> ()
            scf.yield %x : i64
          }
          scf.yield %v3 : i64
        }
        scf.yield %v2 : i64
      } else {
        scf.yield %c0 : i64
      }
      llvm.call @mutex_unlock(%lk) : (!llvm.ptr) -> ()
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @sched_cpu_online_up(%cpu: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %bad = arith.cmpi uge, %cpu, %n : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %lk = llvm.mlir.addressof @hotplug_lock : !llvm.ptr
      llvm.call @mutex_lock(%lk) : (!llvm.ptr) -> ()
      %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
      %g = llvm.mlir.addressof @online_mask : !llvm.ptr
      %fl = native.irq_save
      llvm.call @ticket_lock(%rq) : (!llvm.ptr) -> ()
      %o = llvm.call @bset_set(%g, %cpu) : (!llvm.ptr, i64) -> i64
      llvm.call @ticket_unlock(%rq) : (!llvm.ptr) -> ()
      native.irq_restore %fl
      llvm.call @sched_kick(%cpu) : (i64) -> ()
      llvm.call @mutex_unlock(%lk) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }
}
