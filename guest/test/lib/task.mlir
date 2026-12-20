// Task helpers shared by guest tests, over the scheduler's public
// registry snapshot (sched_tasks).
//
//   t_runtime_ns(t) -> CPU time of task t (ns; sched_task_runtime: a
//       running task's current interval included), -1 when t is not
//       on the registry or the snapshot buffer cannot be allocated.  O(tasks): one snapshot of every registered task.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sched_task_count() -> i64
  llvm.func @sched_task_id(!llvm.ptr) -> i64
  llvm.func @sched_tasks(!llvm.ptr, i64) -> i64

  func.func @t_runtime_ns(%t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %neg = arith.constant -1 : i64
    %id = llvm.call @sched_task_id(%t) : (!llvm.ptr) -> i64
    // Room for tasks spawned between the count and the snapshot.
    %n0 = llvm.call @sched_task_count() : () -> i64
    %max = arith.addi %n0, %c64 : i64
    %rs = layout.size @task_info
    %bytes = arith.muli %max, %rs : i64
    %buf = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %oom = llvm.icmp "eq" %buf, %z : !llvm.ptr
    %n = scf.if %oom -> (i64) {
      scf.yield %c0 : i64
    } else {
      %k = llvm.call @sched_tasks(%buf, %max) : (!llvm.ptr, i64) -> i64
      scf.yield %k : i64
    }
    %rt = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %neg) -> (i64) : i64 {
      %off = arith.muli %i, %rs : i64
      %rec = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rid = layout.load %rec, @task_info::@id : !llvm.ptr -> i64
      %v = layout.load %rec, @task_info::@runtime : !llvm.ptr -> i64
      %hit = arith.cmpi eq, %rid, %id : i64
      %r = arith.select %hit, %v, %acc : i64
      scf.yield %r : i64
    }
    scf.if %oom {
    } else {
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
    }
    return %rt : i64
  }
}
