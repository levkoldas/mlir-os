// Urgency donation against migrating tasks (sched/urgency.mlir,
// sched/task.mlir sched_place).
//
// test_donate_migrate: 8 batch movers sleep 50 us and yield in a loop, so
// they are woken through deques, admitted, stolen and moved between CPUs
// all the time, while 3 interactive donors lend each of them an ever
// higher urgency (every loan reweights).  A loan must reweight a task in
// the run queue that really holds it: lent through a stale queue it
// corrupted two treaps (#GP in tr_erase).  All tasks finish, every mover
// ran and every donor lent.
module {
  llvm.mlir.global internal @movers(dense<0> : tensor<8xi64>) {alignment = 8 : i64} : !llvm.array<8 x i64>
  llvm.mlir.global internal @stop(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @ucount(0 : i64) {alignment = 8 : i64} : i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @sched_yield()
  llvm.func @sched_donate(!llvm.ptr, i64)
  llvm.func @monotonic_ns() -> i64
  func.func private @t_expect(i64, i1, i64) -> i64

  func.func private @mover(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %us50 = arith.constant 50000 : i64
    %sg = llvm.mlir.addressof @stop : !llvm.ptr
    %n = scf.while (%k = %c0) : (i64) -> i64 {
      %s = llvm.load %sg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %go = arith.cmpi eq, %s, %c0 : i64
      scf.condition(%go) %k : i64
    } do {
    ^bb0(%k: i64):
      %x = llvm.call @sleep_ns(%us50) : (i64) -> i1
      llvm.call @sched_yield() : () -> ()
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1 : i64
    }
    return %n : i64
  }

  // Lends every mover a higher urgency than any before, for 200 ms;
  // returns how many loans it made.
  func.func private @donor(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %base = arith.constant 2048 : i64
    %ms200 = arith.constant 200000000 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %t0, %ms200 : i64
    %mg = llvm.mlir.addressof @movers : !llvm.ptr
    %ug = llvm.mlir.addressof @ucount : !llvm.ptr
    %n = scf.while (%k = %c0) : (i64) -> i64 {
      %now = llvm.call @monotonic_ns() : () -> i64
      %more = arith.cmpi slt, %now, %end : i64
      scf.condition(%more) %k : i64
    } do {
    ^bb0(%k: i64):
      scf.for %i = %c0 to %c8 step %c1 : i64 {
        %p = llvm.getelementptr %mg[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %t = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %c = llvm.atomicrmw add %ug, %c1 monotonic : !llvm.ptr, i64
        %u = arith.addi %base, %c : i64
        %fl = native.irq_save
        llvm.call @sched_donate(%t, %u) : (!llvm.ptr, i64) -> ()
        native.irq_restore %fl
      }
      %k1 = arith.addi %k, %c8 : i64
      scf.yield %k1 : i64
    }
    return %n : i64
  }

  func.func @test_donate_migrate() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %mg = llvm.mlir.addressof @movers : !llvm.ptr
    %sg = llvm.mlir.addressof @stop : !llvm.ptr
    llvm.store %c0, %sg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %t = work.spawn @mover(%z) batch
      %p = llvm.getelementptr %mg[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %p atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    }
    %d0 = work.spawn @donor(%z) interactive
    %d1 = work.spawn @donor(%z) interactive
    %d2 = work.spawn @donor(%z) interactive
    %n0 = work.join %d0
    %n1 = work.join %d1
    %n2 = work.join %d2
    %s01 = arith.minsi %n0, %n1 : i64
    %smin = arith.minsi %s01, %n2 : i64
    %lent = arith.cmpi sgt, %smin, %c0 : i64
    %acc0 = func.call @t_expect(%c0, %lent, %c1) : (i64, i1, i64) -> i64
    // The movers outlive every loan: stop them only now.
    llvm.store %c1, %sg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %acc = scf.for %i = %c0 to %c8 step %c1 iter_args(%a = %acc0) -> (i64) : i64 {
      %p = llvm.getelementptr %mg[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %k = work.join %t
      %ran = arith.cmpi sgt, %k, %c0 : i64
      %a1 = func.call @t_expect(%a, %ran, %c2) : (i64, i1, i64) -> i64
      scf.yield %a1 : i64
    }
    return %acc : i64
  }
}
