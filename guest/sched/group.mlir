// Fork/join groups (spec 4.5, 32.5): the runtime of work.group_new,
// work.group_spawn and work.group_wait, and of work.parallel_for's
// children (sched/pfor.mlir).
//
// A group is a child counter plus the parent's continuation: a wait object
// the last child signals, on which the parent task blocks or the parent
// continuation frame is registered (ring0-lower-work).  Children are
// detached stackful tasks (sched_spawn_group: the task records its group
// and reports to it when its function returns, sched/task.mlir).
//
// Counting.  @work_group::@count starts at GROUP_BIAS (2^40) and the parent
// counts its own spawns privately (@spawned); its wait adds spawned - BIAS
// in one atomic operation (seal).  Spawns from anyone else (a child
// splitting its range further) add 1 atomically before the child exists;
// every finished child subtracts 1.  While unsealed the count stays above
// zero (fewer than 2^40 children), so only the seal or a finish after it
// can reach 0: the seal reaching 0 means every child is done and nobody
// waits; a finish reaching 0 signals the wait object.  A parent that spawns
// k children thus pays one shared atomic operation per child finish plus
// one at the wait (Cilk-style batched counting), and a group whose children
// all ran inline (no task could be created, or none was spawned) touches no
// shared counter at all.
//
// Memory: work.group_new (and work_parallel_for) allocate the 56-byte
// group (null when memory runs out: then children run inline, the
// sequential form); the wait releases it.  All operations are O(1).
//
//   work_group_new() -> group | null
//   work_group_spawn(group, fn, arg, class)    fn(arg) -> i64, detached
//   work_group_wait(group)                     block, then free
//   work_group_seal(group) -> i1               true: every child done
//   work_group_waitobj(group) -> wait object   (continuation form)
//   work_group_free(group)
//   work_group_done(group)                     a child finished
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_block(!llvm.ptr) -> i64
  llvm.func @wait_wake(!llvm.ptr, i64)
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @sched_spawn_group(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr) -> !llvm.ptr

  func.func private @work_group_init(%g: !llvm.ptr) {
    %bias = layout.constant @GROUP_BIAS
    %c0 = arith.constant 0 : i64
    layout.store %bias, %g, @work_group::@count : i64, !llvm.ptr
    layout.store %c0, %g, @work_group::@spawned : i64, !llvm.ptr
    %self = llvm.call @sched_current() : () -> !llvm.ptr
    layout.store %self, %g, @work_group::@owner : !llvm.ptr, !llvm.ptr
    %w = layout.addr %g, @work_group::@wait : !llvm.ptr
    llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
    return
  }

  func.func @work_group_new() -> !llvm.ptr {
    %sz = layout.size @work_group
    %g = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %g, %z : !llvm.ptr
    scf.if %ok {
      func.call @work_group_init(%g) : (!llvm.ptr) -> ()
    }
    return %g : !llvm.ptr
  }

  // Starts fn(arg) as a child of g, or runs it here when g is null or no
  // task can be created.
  func.func @work_group_spawn(%g: !llvm.ptr, %fn: !llvm.ptr, %arg: !llvm.ptr, %class: i32) {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %g, %z : !llvm.ptr
    %spawned = scf.if %has -> (i1) {
      %owner = layout.load %g, @work_group::@owner : !llvm.ptr -> !llvm.ptr
      %self = llvm.call @sched_current() : () -> !llvm.ptr
      %mine = llvm.icmp "eq" %owner, %self : !llvm.ptr
      // Counted before the child can finish: privately by the owner,
      // atomically by anyone else.
      scf.if %mine {
      } else {
        %cp = layout.addr %g, @work_group::@count : !llvm.ptr
        %o = llvm.atomicrmw add %cp, %c1 seq_cst : !llvm.ptr, i64
      }
      %t = llvm.call @sched_spawn_group(%fn, %arg, %class, %g) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr) -> !llvm.ptr
      %ok = llvm.icmp "ne" %t, %z : !llvm.ptr
      scf.if %ok {
        scf.if %mine {
          %sp = layout.addr %g, @work_group::@spawned : !llvm.ptr
          %n = llvm.load %sp : !llvm.ptr -> i64
          %n1 = arith.addi %n, %c1 : i64
          llvm.store %n1, %sp : i64, !llvm.ptr
        }
      } else {
        scf.if %mine {
        } else {
          %cp = layout.addr %g, @work_group::@count : !llvm.ptr
          %o = llvm.atomicrmw sub %cp, %c1 seq_cst : !llvm.ptr, i64
        }
      }
      scf.yield %ok : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    scf.if %spawned {
    } else {
      %r = llvm.call %fn(%arg) : !llvm.ptr, (!llvm.ptr) -> i64
    }
    return
  }

  // A child of g finished (sched/task.mlir task_entry).
  func.func @work_group_done(%g: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %cp = layout.addr %g, @work_group::@count : !llvm.ptr
    %old = llvm.atomicrmw sub %cp, %c1 seq_cst : !llvm.ptr, i64
    %last = arith.cmpi eq, %old, %c1 : i64
    scf.if %last {
      %w = layout.addr %g, @work_group::@wait : !llvm.ptr
      llvm.call @wait_wake(%w, %c0) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Adds the owner's private count and drops the bias; true when every
  // child has finished (nobody signals the wait object then).
  func.func @work_group_seal(%g: !llvm.ptr) -> i1 {
    %t = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %g, %z : !llvm.ptr
    %r = scf.if %none -> (i1) {
      scf.yield %t : i1
    } else {
      %bias = layout.constant @GROUP_BIAS
      %n = layout.load %g, @work_group::@spawned : !llvm.ptr -> i64
      %d = arith.subi %n, %bias : i64
      %cp = layout.addr %g, @work_group::@count : !llvm.ptr
      %old = llvm.atomicrmw add %cp, %d seq_cst : !llvm.ptr, i64
      %new = arith.addi %old, %d : i64
      %c0 = arith.constant 0 : i64
      %done = arith.cmpi eq, %new, %c0 : i64
      scf.yield %done : i1
    }
    return %r : i1
  }

  func.func @work_group_waitobj(%g: !llvm.ptr) -> !llvm.ptr {
    %w = layout.addr %g, @work_group::@wait : !llvm.ptr
    return %w : !llvm.ptr
  }

  func.func @work_group_free(%g: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %g, %z : !llvm.ptr
    scf.if %has {
      llvm.call @free(%g) : (!llvm.ptr) -> ()
    }
    return
  }

  // Seals g and blocks until its children finished.  The wait goes
  // through the object's lock, so the last child has left the group when
  // it returns and the caller may release the group's memory.
  func.func private @work_group_join(%g: !llvm.ptr) {
    %done = func.call @work_group_seal(%g) : (!llvm.ptr) -> i1
    scf.if %done {
    } else {
      %w = func.call @work_group_waitobj(%g) : (!llvm.ptr) -> !llvm.ptr
      %v = llvm.call @wait_block(%w) : (!llvm.ptr) -> i64
    }
    return
  }

  func.func @work_group_wait(%g: !llvm.ptr) {
    func.call @work_group_join(%g) : (!llvm.ptr) -> ()
    func.call @work_group_free(%g) : (!llvm.ptr) -> ()
    return
  }
}
