// Per-CPU block (spec 4.2): one 512-byte block per logical CPU in
// @percpu_blocks (guest/core/percpu.mlir), addressed through GS_BASE; gs:0
// holds the block's own address.  Fields are named through
// `work.percpu_ref @percpu::@f` (this CPU), `work.percpu_ref_of %cpu, ...`
// (any CPU) and `work.percpu_add` (one gs-relative locked add).
module {
  // KVM pvclock_vcpu_time_info (Documentation/virt/kvm/x86/msr.rst).
  layout.struct @pvclock_info expect_size 32 {
    layout.field @version : i32
    layout.field @pad0 : i32
    layout.field @tsc_timestamp : i64
    layout.field @system_time : i64
    layout.field @tsc_to_system_mul : i32
    layout.field @tsc_shift : i8
    layout.field @flags : i8
    layout.field @pad1 : i8 count 2
  }

  // KVM kvm_steal_time (MSR_KVM_STEAL_TIME), 64 bytes.
  layout.struct @steal_time expect_size 64 {
    layout.field @steal : i64
    layout.field @version : i32
    layout.field @flags : i32
    layout.field @preempted : i8
    layout.field @pad0 : i8 count 3
    layout.field @pad1 : i32 count 11
  }

  layout.struct @percpu align 64 expect_size 512 {
    layout.field @self : !llvm.ptr
    layout.field @cpu_id : i64          // dense logical id, BSP = 0
    layout.field @apic_id : i64
    layout.field @need_resched : i64
    layout.field @idle : i64            // nonzero while in the idle loop
    layout.field @pv_eoi : i32          // KVM PV-EOI word
    layout.field @pad0 : i32
    layout.field @preempt_count : i64
    layout.field @node : i64            // NUMA node
    layout.field @pvclock : @pvclock_info   // own cache line at 64
    layout.field @membw_bytes : i64     // bytes bulk paths streamed here
                                        // (sched/membw.mlir)
    layout.field @membw_seen : i64      // membw_bytes at the last charge
    layout.field @membw_run : i64       // running task's rate, bytes per us
    layout.field @frames : i64          // continuation frames allocated
                                        // here (sched/continuation.mlir)
    layout.field @steal : @steal_time       // own cache line at 128
    layout.field @irq_depth : i64       // interrupt nesting depth
    layout.field @serial_cont : i64     // 1 while the pre-task line in
                                        // serial_buf is partly on the wire
    layout.field @irq_serial_len : i64  // interrupt-context line buffer
    layout.field @irq_serial_buf : i8 count 120
    layout.field @isr_entries : i64     // interrupt entries on this CPU
    layout.field @serial_ring : !llvm.ptr   // console output @spsc
                                        // (io/serial.mlir), null: direct
    layout.field @irq_start : i64       // monotonic ns at interrupt entry
    layout.field @irq_ns : i64          // interrupt time on this CPU
                                        // (sched/account.mlir)
    layout.field @coarse_ns : i64       // monotonic ns of the last
                                        // scheduler event (clock_coarse_ns)
    layout.field @steal_ns : i64        // host steal time accounted here
    layout.field @serial_len : i64      // line buffer at 384 of code
                                        // running before this CPU has a
                                        // current task (tasks have
                                        // @task::@line)
    layout.field @serial_buf : i8 count 120
  }
}
