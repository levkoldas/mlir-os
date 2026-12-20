// Test runner records (guest/test/runner.mlir).
module {
  // One running test: slot 0 is the serial phase's, slot 1 + w the
  // concurrent phase's worker w.  `running` is the test's table index + 1
  // (0: idle), written last (release) before the test starts and cleared
  // first after it returns; the watchdog reads it (acquire), `deadline`
  // and `limit` (ns), `steal0` and `running` again.  `task` is the task
  // running the test (t_skip finds its slot by it) and `reason` the static
  // C string its t_skip recorded (0: none).  `steal0` is every CPU's KVM
  // steal time at the test's start (core/clock.mlir kvm_steal_snap): the
  // watchdog moves the deadline out by the most steal any CPU accrued
  // since.  Each worker writes only its own slot (whole cache lines).
  layout.struct @test_slot align 64 expect_size 576 {
    layout.field @running : i64
    layout.field @deadline : i64
    layout.field @limit : i64
    layout.field @task : !llvm.ptr
    layout.field @reason : i64
    layout.field @steal0 : i64 count @MAX_CPUS
  }
}
