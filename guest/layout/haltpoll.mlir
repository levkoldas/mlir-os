// Guest halt polling (io/haltpoll.mlir).  The window bounds and growth
// are the defaults of Linux's haltpoll cpuidle governor
// (drivers/cpuidle/governors/haltpoll.c: guest_halt_poll_ns,
// guest_halt_poll_grow_start, grow and shrink factor 2).
module {
  layout.const @HALTPOLL_MAX_NS = 200000
  layout.const @HALTPOLL_GROW_START_NS = 50000
  layout.const @HALTPOLL_CPUS = 256
  // MSR_KVM_POLL_CONTROL (0x4b564d05): bit 0 set = the host halt-polls
  // this vCPU (Linux arch/x86/include/uapi/asm/kvm_para.h).
  layout.const @MSR_KVM_POLL_CONTROL = 1263947013

  // One CPU's halt-polling state, on its own cache line.
  layout.struct @haltpoll_cpu align 64 expect_size 64 {
    layout.field @mode : i64            // 0 not set up, 1 guest polls (host halt polling off), 2 halt only
    layout.field @limit : i64           // guest poll window ns
    layout.field @dev_end : i64         // end of the last device poll round on this CPU (monotonic ns)
    layout.field @dev_ns : i64          // time that round spent polling
    layout.field @pad : i64 count 4
  }
}
