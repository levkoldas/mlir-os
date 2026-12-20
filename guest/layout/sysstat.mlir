// System statistics sampler of guest/desktop/sysstat.mlir: raw counter
// readings, the derived snapshot subscribers receive, and the sampler's
// state (one heap record, allocated by sysstat_start).
module {
  layout.const @SYSSTAT_SUBS = 8                 // subscribers at once
  layout.const @SYSSTAT_PERIOD_NS = 1000000000   // 1 Hz while subscribed
  // Bytes per page of mm/phys.mlir's counts (4 KiB frames).
  layout.const @SYSSTAT_PAGE_BYTES = 4096
  // Columns of sysstat_history: time ns, CPU busy permille, rx and tx
  // bytes per second, memory used bytes.
  layout.const @SYSSTAT_HCOLS = 5
  // sysstat_stat keys.
  layout.const @SYSSTAT_SAMPLES = 0      // snapshots taken since start
  layout.const @SYSSTAT_ARMED = 1        // 1: waiting on its 1 s deadline
  layout.const @SYSSTAT_SUBSCRIBERS = 2

  // Counters as read (cumulative), per CPU busy / idle task-clock ns.
  layout.struct @sysstat_raw expect_size 1128 {
    layout.field @t_ns : i64             // monotonic_ns
    layout.field @ncpu : i64
    layout.field @rx : i64               // net_stat 12, bytes
    layout.field @tx : i64               // net_stat 13, bytes
    layout.field @switches : i64
    layout.field @irqs : i64
    layout.field @free_pages : i64
    layout.field @total_pages : i64
    layout.field @store_segs : i64       // 0 without a store
    layout.field @store_free : i64
    layout.field @runnable : i64
    layout.field @tasks : i64
    layout.field @link : i64
    layout.field @busy : i64 count @MAX_CPUS
    layout.field @idle : i64 count @MAX_CPUS
  }

  // One sample, derived from two readings (sysstat_snapshot, callbacks).
  layout.struct @sysstat_snap expect_size 656 {
    layout.field @t_ns : i64             // monotonic ns of the reading
    layout.field @dt_ns : i64            // interval since the previous reading
    layout.field @seq : i64              // 1 for the first sample since start
    layout.field @ncpu : i64
    layout.field @cpu_pm : i64           // all CPUs busy, permille of busy + idle
    layout.field @mem_total : i64        // bytes managed by the page allocator
    layout.field @mem_used : i64         // bytes not free
    layout.field @rx_bps : i64           // bytes per second received
    layout.field @tx_bps : i64           // bytes per second sent
    layout.field @rx_bytes : i64         // bytes received since boot
    layout.field @tx_bytes : i64
    layout.field @link : i64             // 1 link up
    layout.field @store_total : i64      // bytes of the default store's segments, 0: none
    layout.field @store_used : i64       // bytes of its segments in use
    layout.field @runnable : i64         // tasks running or queued, all CPUs
    layout.field @tasks : i64            // tasks on the registry
    layout.field @switches_ps : i64      // context switches per second
    layout.field @irqs_ps : i64          // interrupts per second
    layout.field @cpu_each : i64 count @MAX_CPUS // per CPU busy permille
  }

  layout.struct @sysstat expect_size 3136 {
    layout.field @lock : i64
    layout.field @nsubs : i64
    layout.field @armed : i64
    layout.field @samples : i64
    layout.field @calling : i64          // subscriber slot being called, -1
    layout.field @caller : !llvm.ptr     // task calling it
    layout.field @next : i64             // next sampling deadline
    layout.field @have : i64             // @snap holds a sample
    layout.field @wake : @wait           // subscriptions 0 -> 1 and 1 -> 0
    layout.field @fn : !llvm.ptr count @SYSSTAT_SUBS
    layout.field @ctx : !llvm.ptr count @SYSSTAT_SUBS
    layout.field @prev : @sysstat_raw
    layout.field @cur : @sysstat_raw
    layout.field @snap : @sysstat_snap
  }
}
