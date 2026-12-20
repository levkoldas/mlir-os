// Scheduler task registry (sched/registry.mlir).
//
// Registry: every spawned task from creation until it is released is on
// the doubly linked list of the CPU that spawned it, under that list's
// spinlock (interrupts off while held); ids are unique and never reused,
// each CPU taking blocks of 1024 from a global counter.  Per-CPU idle
// tasks are not on it.
//   sched_task_id(t) -> id
//   sched_task_count() -> tasks on the registry (the per-CPU counts summed
//       by a work.parallel_reduce, whose runtime grain keeps the usual few
//       dozen loads in the caller)
//   sched_tasks(out, max) -> n   snapshot of up to max tasks (per spawning
//       CPU, newest first), 6 words each: {id, class, state (0..3; a
//       handoff joiner reads blocked), cpu, runtime ns (sched_task_runtime:
//       a running task's current interval included), fn}
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @cpu_id() -> i64
  llvm.func @sched_task_runtime(!llvm.ptr) -> i64

  // Registry per CPU (@registry).
  llvm.mlir.global internal @regs(dense<0> : tensor<512xi64>) {alignment = 64 : i64} : !llvm.array<512 x i64>
  llvm.mlir.global internal @reg_blocks(0 : i64) {alignment = 64 : i64} : i64

  //===-- task registry ------------------------------------------------------===//

  func.func private @reg_of(%cpu: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @regs : !llvm.ptr
    %sz = layout.size @registry
    %o = arith.muli %cpu, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Numbers t and puts it at the head of this CPU's registry list.
  func.func @sched_reg_add(%t: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c1024 = arith.constant 1024 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %r = func.call @reg_of(%cpu) : (i64) -> !llvm.ptr
    llvm.call @spin_lock(%r) : (!llvm.ptr) -> ()
    %np = layout.addr %r, @registry::@next_id : !llvm.ptr
    %ep = layout.addr %r, @registry::@id_end : !llvm.ptr
    %next = llvm.load %np : !llvm.ptr -> i64
    %end = llvm.load %ep : !llvm.ptr -> i64
    %out = arith.cmpi eq, %next, %end : i64
    %ids:2 = scf.if %out -> (i64, i64) {
      %bg = llvm.mlir.addressof @reg_blocks : !llvm.ptr
      %blk = llvm.atomicrmw add %bg, %c1024 monotonic : !llvm.ptr, i64
      %first = arith.addi %blk, %c1 : i64
      %last = arith.addi %first, %c1024 : i64
      scf.yield %first, %last : i64, i64
    } else {
      scf.yield %next, %end : i64, i64
    }
    %id1 = arith.addi %ids#0, %c1 : i64
    llvm.store %id1, %np : i64, !llvm.ptr
    llvm.store %ids#1, %ep : i64, !llvm.ptr
    layout.store %ids#0, %t, @task::@id : i64, !llvm.ptr
    layout.store %cpu, %t, @task::@reg_cpu : i64, !llvm.ptr
    %hp = layout.addr %r, @registry::@head : !llvm.ptr
    %head = llvm.load %hp : !llvm.ptr -> !llvm.ptr
    layout.store %head, %t, @task::@reg_next : !llvm.ptr, !llvm.ptr
    layout.store %z, %t, @task::@reg_prev : !llvm.ptr, !llvm.ptr
    %hn.z = llvm.mlir.zero : !llvm.ptr
    %hn = llvm.icmp "eq" %head, %hn.z : !llvm.ptr
    scf.if %hn {
    } else {
      layout.store %t, %head, @task::@reg_prev : !llvm.ptr, !llvm.ptr
    }
    llvm.store %t, %hp : !llvm.ptr, !llvm.ptr
    %cp = layout.addr %r, @registry::@count : !llvm.ptr
    %cnt = llvm.load %cp : !llvm.ptr -> i64
    %cnt1 = arith.addi %cnt, %c1 : i64
    llvm.store %cnt1, %cp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.call @spin_unlock(%r) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return
  }

  func.func @sched_reg_remove(%t: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %cpu = layout.load %t, @task::@reg_cpu : !llvm.ptr -> i64
    %r = func.call @reg_of(%cpu) : (i64) -> !llvm.ptr
    %hp = layout.addr %r, @registry::@head : !llvm.ptr
    %fl = native.irq_save
    llvm.call @spin_lock(%r) : (!llvm.ptr) -> ()
    %next = layout.load %t, @task::@reg_next : !llvm.ptr -> !llvm.ptr
    %prev = layout.load %t, @task::@reg_prev : !llvm.ptr -> !llvm.ptr
    %pn.z = llvm.mlir.zero : !llvm.ptr
    %pn = llvm.icmp "eq" %prev, %pn.z : !llvm.ptr
    scf.if %pn {
      llvm.store %next, %hp : !llvm.ptr, !llvm.ptr
    } else {
      layout.store %next, %prev, @task::@reg_next : !llvm.ptr, !llvm.ptr
    }
    %nn.z = llvm.mlir.zero : !llvm.ptr
    %nn = llvm.icmp "eq" %next, %nn.z : !llvm.ptr
    scf.if %nn {
    } else {
      layout.store %prev, %next, @task::@reg_prev : !llvm.ptr, !llvm.ptr
    }
    %cp = layout.addr %r, @registry::@count : !llvm.ptr
    %cnt = llvm.load %cp : !llvm.ptr -> i64
    %cnt1 = arith.subi %cnt, %c1 : i64
    llvm.store %cnt1, %cp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.call @spin_unlock(%r) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return
  }

  func.func @sched_task_count() -> i64 {
    %c0 = arith.constant 0 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %sum = work.parallel_reduce addi %c0 to %n {
    ^bb0(%c: i64):
      %r = func.call @reg_of(%c) : (i64) -> !llvm.ptr
      %cp = layout.addr %r, @registry::@count : !llvm.ptr
      %v = llvm.load %cp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      work.reduce_yield %v
    }
    return %sum : i64
  }

  func.func @sched_task_id(%t: !llvm.ptr) -> i64 {
    %v = layout.load %t, @task::@id : !llvm.ptr -> i64
    return %v : i64
  }

  // State and cpu are read without the run-queue lock: each is a single
  // word, so a record is a consistent-enough sample of a live task.  The
  // runtime takes the lock of the task's run queue (registry lock, then
  // run-queue lock: nothing holding a run-queue lock takes a registry one).
  func.func @sched_tasks(%out: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %cpus = llvm.load %cg : !llvm.ptr -> i64
    %total = scf.for %c = %c0 to %cpus step %c1 iter_args(%n0 = %c0) -> (i64) : i64 {
      %r = func.call @reg_of(%c) : (i64) -> !llvm.ptr
      %hp = layout.addr %r, @registry::@head : !llvm.ptr
      %fl = native.irq_save
      llvm.call @spin_lock(%r) : (!llvm.ptr) -> ()
      %head = llvm.load %hp : !llvm.ptr -> !llvm.ptr
      %res:2 = scf.while (%t = %head, %n = %n0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
        %tn.z = llvm.mlir.zero : !llvm.ptr
        %tn = llvm.icmp "eq" %t, %tn.z : !llvm.ptr
        %room = arith.cmpi ult, %n, %max : i64
        %live = arith.xori %tn, %true : i1
        %go = arith.andi %live, %room : i1
        scf.condition(%go) %t, %n : !llvm.ptr, i64
      } do {
      ^bb0(%t2: !llvm.ptr, %n2: i64):
        %isz = layout.size @task_info
        %base = arith.muli %n2, %isz : i64
        %rec = llvm.getelementptr %out[%base] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %id = layout.load %t2, @task::@id : !llvm.ptr -> i64
        %cls = layout.load %t2, @task::@class : !llvm.ptr -> i64
        %stp = layout.addr %t2, @task::@state : !llvm.ptr
        %st0 = llvm.load %stp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        // Joining by handoff is waiting for the child: reported blocked.
        %c4h = arith.constant 4 : i64
        %c2h = arith.constant 2 : i64
        %ho = arith.cmpi eq, %st0, %c4h : i64
        %st = arith.select %ho, %c2h, %st0 : i64
        %cpup = layout.addr %t2, @task::@cpu : !llvm.ptr
        %cpu = llvm.load %cpup atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %rt = llvm.call @sched_task_runtime(%t2) : (!llvm.ptr) -> i64
        %fn = layout.load %t2, @task::@fn : !llvm.ptr -> !llvm.ptr
        %fni = llvm.ptrtoint %fn : !llvm.ptr to i64
        layout.store %id, %rec, @task_info::@id : i64, !llvm.ptr
        layout.store %cls, %rec, @task_info::@class : i64, !llvm.ptr
        layout.store %st, %rec, @task_info::@state : i64, !llvm.ptr
        layout.store %cpu, %rec, @task_info::@cpu : i64, !llvm.ptr
        layout.store %rt, %rec, @task_info::@runtime : i64, !llvm.ptr
        layout.store %fni, %rec, @task_info::@fn : i64, !llvm.ptr
        %next = layout.load %t2, @task::@reg_next : !llvm.ptr -> !llvm.ptr
        %n3 = arith.addi %n2, %c1 : i64
        scf.yield %next, %n3 : !llvm.ptr, i64
      }
      llvm.call @spin_unlock(%r) : (!llvm.ptr) -> ()
      native.irq_restore %fl
      scf.yield %res#1 : i64
    }
    return %total : i64
  }
}
