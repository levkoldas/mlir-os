// RUN: r0-opt %s --ring0-expand-work | FileCheck %s
// RUN: r0-opt %s --ring0-expand-work --ring0-insert-yield-checks | FileCheck %s --check-prefix=YC

// A deadline wait: the deadline timer record in the frame, then the wait,
// the poll fallback (yielding) and the passed-deadline path.
// CHECK-LABEL: func.func @await
// CHECK: layout.size @wait_deadline
// CHECK: %[[R:.*]] = llvm.alloca
// CHECK: llvm.call @wait_deadline_arm(%[[R]], %arg0, %arg1)
// CHECK: work.wait %arg0
// CHECK: llvm.call @wait_deadline_disarm(%[[R]])
// CHECK: llvm.call @wait_signalled
// CHECK: work.yield
func.func @await(%o: !llvm.ptr, %d: i64) -> (i64, i1) {
  %v, %t = work.await %o until %d
  return %v, %t : i64, i1
}

// A periodic loop on the absolute grid: a task sleeps on the timer heap;
// the next tick skips missed grid points.
// CHECK-LABEL: func.func @periodic
// CHECK: %[[T0:.*]] = llvm.call @monotonic_ns
// CHECK: ^bb1(%[[K:.*]]: i64):
// CHECK: arith.muli %[[K]], %arg0
// CHECK: llvm.call @sleep_ns
// CHECK: arith.maxsi
// CHECK: llvm.store
// CHECK: arith.divsi
// CHECK: cf.cond_br %{{.*}}, ^bb1
func.func @periodic(%p: i64, %x: !llvm.ptr) {
  work.periodic every %p {
  ^bb0(%k: i64, %late: i64):
    llvm.store %late, %x : i64, !llvm.ptr
    %c10 = arith.constant 10 : i64
    %more = arith.cmpi ult, %k, %c10 : i64
    work.periodic_next %more
  }
  return
}

// In a continuation the sleep is a deadline await on a private object.
// CHECK-LABEL: func.func @periodic_cont
// CHECK: llvm.call @wait_init
// CHECK: llvm.call @wait_reset
// CHECK: llvm.call @wait_deadline_arm
// CHECK-NOT: llvm.call @sleep_ns
// CHECK-LABEL: func.func @loops
func.func @periodic_cont(%x: !llvm.ptr) attributes {work.continuation} {
  %p = arith.constant 1000 : i64
  %f = arith.constant false
  work.periodic every %p {
  ^bb0(%k: i64, %late: i64):
    work.periodic_next %f
  }
  return
}

// Compiler-inserted scheduling points: a call-free loop of a continuation
// checks every K-th iteration; a loop with a call every iteration; a loop
// that suspends (the poll loop of the await) none.
// YC-LABEL: func.func @loops
// YC: ^bb1(%{{.*}}: i64):
// YC-NEXT: work.yield_check every 1024
// YC: (%{{.*}}: i64):
// YC-NEXT: work.yield_check every 1{{$}}
// YC-NOT: work.yield_check
func.func @loops(%x: !llvm.ptr) attributes {work.continuation} {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %n = llvm.load %x : !llvm.ptr -> i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %m = arith.cmpi slt, %i, %n : i64
  cf.cond_br %m, ^b, ^e(%c0 : i64)
^b:
  llvm.store %i, %x : i64, !llvm.ptr
  %i1 = arith.addi %i, %c1 : i64
  cf.br ^h(%i1 : i64)
^e(%j: i64):
  %m2 = arith.cmpi slt, %j, %n : i64
  cf.cond_br %m2, ^c, ^f
^c:
  func.call @g() : () -> ()
  %j1 = arith.addi %j, %c1 : i64
  cf.br ^e(%j1 : i64)
^f:
  %v, %t = work.await %x until %n
  return
}
func.func private @g()

// A continuation's CRC, sort and BLAKE3 must not block the executor, yet keep the
// parallel kernels: above the library's cutoff the parallel entry runs as
// a group child the frame suspends on (its record in the entry block, so
// in the frame), below it the sequential kernel runs inline.
// CHECK-LABEL: func.func @lib
// CHECK: llvm.alloca %{{.*}} x i64
// CHECK: llvm.alloca %{{.*}} x i64
// CHECK: %[[T:.*]] = llvm.call @crc_par_chunks(%arg1)
// CHECK: arith.cmpi ugt, %[[T]]
// CHECK: %[[G:.*]] = work.group_new
// CHECK: work.group_spawn %[[G]], @crc32c__task(%{{.*}}) io
// CHECK: work.group_wait %[[G]]
// CHECK: llvm.call @crc32c_seq(%{{.*}}, %arg0, %arg1) : (i32, !llvm.ptr, i64) -> i32
// CHECK: layout.constant @IPS_STRIPE_MIN
// CHECK: arith.cmpi uge, %arg1
// CHECK: work.group_spawn %{{.*}}, @sort_u64_par__task(%{{.*}}) io
// CHECK: work.group_wait
// CHECK: llvm.call @sort_u64(%arg0, %arg1) : (!llvm.ptr, i64) -> ()
// CHECK: %[[B:.*]] = layout.constant @B3_PAR_MIN
// CHECK: %[[BMIN:.*]] = arith.shli %[[B]]
// CHECK: arith.cmpi ugt, %arg1, %[[BMIN]]
// CHECK: work.group_spawn %{{.*}}, @blake3_digest__task(%{{.*}}) io
// CHECK: work.group_wait
// CHECK: llvm.call @blake3_digest_seq(%arg0, %arg0, %arg1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
// Other digests stay for ring0-lower-library.
// CHECK: algo.hash sha256
// A task's ops stay for ring0-lower-library.
// CHECK-LABEL: func.func @lib_task
// CHECK: algo.crc crc32c
// CHECK: algo.sort
// The task helpers (one per module and entry) call the parallel entries.
// CHECK-DAG: func.func private @crc32c__task(%{{.*}}: !llvm.ptr) -> i64
// CHECK-DAG: llvm.call @crc32c(%{{.*}}, %{{.*}}, %{{.*}}) : (i32, !llvm.ptr, i64) -> i32
// CHECK-DAG: func.func private @sort_u64_par__task(%{{.*}}: !llvm.ptr) -> i64
// CHECK-DAG: llvm.call @sort_u64_par(%{{.*}}, %{{.*}}) : (!llvm.ptr, i64) -> ()
// CHECK-DAG: func.func private @blake3_digest__task(%{{.*}}: !llvm.ptr) -> i64
// CHECK-DAG: llvm.call @blake3_digest(%{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, i64) -> ()
func.func @lib(%p: !llvm.ptr, %n: i64) attributes {work.continuation} {
  %s = arith.constant 0 : i32
  %c = algo.crc crc32c %s, %p, %n
  llvm.store %c, %p : i32, !llvm.ptr
  algo.sort %p, %n
  algo.hash blake3 %p, %p, %n
  algo.hash sha256 %p, %p, %n
  return
}
func.func @lib_task(%p: !llvm.ptr, %n: i64) {
  %s = arith.constant 0 : i32
  %c = algo.crc crc32c %s, %p, %n
  llvm.store %c, %p : i32, !llvm.ptr
  algo.sort %p, %n
  return
}
