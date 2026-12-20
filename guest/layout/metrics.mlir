// Time-series metrics (guest/core/metrics.mlir): per-second samples kept in
// a raw block of METRICS_BLOCK rows, then compressed into a ring of
// METRICS_RING encoded blocks.
module {
  layout.const @METRICS_BLOCK = 64
  layout.const @METRICS_RING = 16
  // 1-based Fenwick tree over 32 log2 lateness buckets (index 0 unused).
  layout.const @METRICS_HIST = 32

  // One encoded block of METRICS_BLOCK samples.
  layout.struct @metrics_block expect_size 3984 {
    layout.field @t_bits : i64               // dod bit length
    layout.field @t_buf : i8 count 584       // timestamps, delta-of-delta
    layout.field @sw_stream : i8 count 260   // switches: i64 base + 63 i32 deltas
    layout.field @irq_nruns : i64
    layout.field @irq_base : i64             // interrupts at row 0
    layout.field @irq_vals : i64 count @METRICS_BLOCK    // per-row increase, run-length
    layout.field @irq_counts : i64 count @METRICS_BLOCK
    layout.field @rx_len : i64
    layout.field @rx_buf : i8 count 640      // zigzag varints: row 0, deltas
    layout.field @tx_len : i64
    layout.field @tx_buf : i8 count 640
    layout.field @mem_bitmap : i8 count 8    // ALP exception bitmap
    layout.field @mem_len : i64
    layout.field @mem_buf : i8 count 640     // zigzag varints of ALP output
    layout.field @cpu_len : i64
    layout.field @cpu_buf : i8 count 128     // zigzag varints: row 0, deltas
  }

  // Rate columns kept as KLL sketches since boot (@metrics::@rates).
  layout.const @METRICS_RATES = 4      // switches, interrupts, rx, tx bytes per s
  layout.const @METRICS_COLS = 7       // time, switches, interrupts, rx and
                                       // tx bytes, free %, CPU busy permille

  layout.struct @metrics expect_size 44048 {
    layout.field @lock : i64
    layout.field @cur_n : i64
    layout.field @ring_next : i64
    layout.field @ring_count : i64
    layout.field @ring : !llvm.ptr           // METRICS_RING blocks
    layout.field @t : i64 count @METRICS_BLOCK           // raw block columns
    layout.field @sw : i64 count @METRICS_BLOCK
    layout.field @irq : i64 count @METRICS_BLOCK
    layout.field @rx : i64 count @METRICS_BLOCK          // bytes received
    layout.field @tx : i64 count @METRICS_BLOCK          // bytes sent
    layout.field @mem : i64 count @METRICS_BLOCK         // free memory, 0.01 % units
    layout.field @cpu : i64 count @METRICS_BLOCK         // CPU busy permille
    layout.field @late : i64 count 33        // Fenwick tree, ns lateness
    layout.field @have_prev : i64            // prev_* hold the last sample
    layout.field @prev_t : i64
    layout.field @prev : i64 count @METRICS_RATES   // cumulative counters
    layout.field @rates : @kll count @METRICS_RATES // per-second rates since boot
    layout.field @prev_busy : i64            // busy ns of all CPUs, last sample
    layout.field @prev_idle : i64            // idle ns of all CPUs, last sample
  }
}
