// core/nmiwd: a kernel in which no task can run is reported by the NMI
// watchdog.  test_nmiwd_stall (verify case `nmiwd`, tools/cases/nmiwd.sh)
// pins one task to every other CPU that disables interrupts and spins
// forever, then does the same itself: no CPU schedules or takes a timer
// interrupt again, so neither the heartbeat task nor the runner's
// per-test watchdog task runs.  The HPET NMI on CPU 0 finds the heartbeat
// older than 20 s and panics ("watchdog: no task ran for (ms)") with the
// frame CPU 0 was spinning in.  The test never returns.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @cpu_id() -> i64
  llvm.func @sched_spawn_on(!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
  llvm.func @sched_detach(!llvm.ptr)

  // Interrupts off and a spin that never ends.
  func.func private @nmiwd_wedge(%unused: !llvm.ptr) -> i64 {
    native.cli
    scf.while : () -> () {
      native.pause
      %t = arith.constant true
      scf.condition(%t)
    } do {
      scf.yield
    }
    %c0 = arith.constant 0 : i64
    return %c0 : i64
  }

  func.func @test_nmiwd_stall() -> i64 attributes {test.cases = "nmiwd"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %batch = arith.constant 2 : i32
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %me = llvm.call @cpu_id() : () -> i64
    %fp = work.fn_addr @nmiwd_wedge
    scf.for %c = %c0 to %n step %c1 : i64 {
      %other = arith.cmpi ne, %c, %me : i64
      scf.if %other {
        %t = llvm.call @sched_spawn_on(%fp, %null, %batch, %c) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
        %got = llvm.icmp "ne" %t, %null : !llvm.ptr
        scf.if %got {
          llvm.call @sched_detach(%t) : (!llvm.ptr) -> ()
        }
      }
    }
    %r = func.call @nmiwd_wedge(%null) : (!llvm.ptr) -> i64
    return %r : i64
  }
}
