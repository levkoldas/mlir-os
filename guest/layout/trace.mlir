// Trace rings and sampled latency records (core/trace.mlir).
module {
  // Event kinds; kind k is bit k of the enable mask (@trace_mask).
  layout.const @TRACE_IRQ = 1          // a vector, b interrupted rip
  layout.const @TRACE_EXC = 2          // a vector, b rip
  layout.const @TRACE_PANIC = 3        // a code
  layout.const @TRACE_SWITCH = 4       // a previous task id, b next task id
  layout.const @TRACE_WAKE = 5         // a task id, b its last cpu
  layout.const @TRACE_VIRTIO = 6       // a queue, b used length
  layout.const @TRACE_TIMER = 7        // a callback address
  // Sampled latencies: interrupt entry to handler exit, wake-up to run,
  // virtio submit to complete.  Latency kind l is mask bit TRACE_LAT + l.
  layout.const @TRACE_LAT = 8
  layout.const @TRACE_LAT_IRQ = 0
  layout.const @TRACE_LAT_WAKE = 1
  layout.const @TRACE_LAT_VIRTIO = 2
  layout.const @TRACE_LAT_KINDS = 3
  // Timer-tick stack samples (core/trace.mlir trace_sample): one
  // TRACE_SAMPLE record {a interrupted rip, b return addresses n} followed
  // by ceil(n / 2) TRACE_STACK records {a, b: the next two return
  // addresses, innermost first; b = 0 past the n-th}.  TRACE_STACK is a
  // record kind, not a mask bit: it is written only behind a sample.
  layout.const @TRACE_SAMPLE = 11
  layout.const @TRACE_STACK = 12
  layout.const @TRACE_SAMPLE_DEPTH = 8 // return addresses per sample
  layout.const @TRACE_KINDS = 12       // mask bits 1 .. 11
  layout.const @TRACE_NAMES = 13       // named kinds: the mask kinds and TRACE_STACK
  layout.const @TRACE_RING = 256       // records per CPU (power of two)
  layout.const @TRACE_LAT_LAST = 64    // sampled records kept per CPU
  layout.const @TRACE_MERGE_BINS = 128 // sketch buckets per merge task
  layout.const @TRACE_LAT_PERIOD = 64  // default 1-in-N sampling
  layout.const @TRACE_PEND = 256       // in-flight begin slots (power of two)

  layout.struct @trace_rec expect_size 32 {
    layout.field @tsc : i64
    layout.field @seq : i32            // per-CPU sequence number, low bits
                                       // (~seq while being written)
    layout.field @kind : i16
    layout.field @pad : i16
    layout.field @a : i64
    layout.field @b : i64
  }

  layout.struct @trace_lat_rec expect_size 24 {
    layout.field @tsc : i64            // end of the sampled operation
    layout.field @kind : i32           // TRACE_LAT_*
    layout.field @seq : i32            // per-CPU sample number, low bits
                                       // (~seq while being written)
    layout.field @cycles : i64
  }

  // Per-CPU trace state, written only by its CPU with interrupts off.
  layout.struct @trace_cpu align 64 expect_size 63360 {
    layout.field @head : i64           // records ever written
    layout.field @lat_left : i64       // operations until the next sample
    layout.field @lat_head : i64       // sampled records ever written
    layout.field @pad : i64 count 5
    // One DDSketch per latency kind (lib/sketch/ddsketch.mlir).
    layout.field @lat : @dds count @TRACE_LAT_KINDS
    layout.field @lat_last : @trace_lat_rec count @TRACE_LAT_LAST
    layout.field @recs : @trace_rec count @TRACE_RING
  }

  // A sampled operation in flight: its key (task, queue/head) and start.
  layout.struct @trace_pend expect_size 16 {
    layout.field @key : i64
    layout.field @tsc : i64
  }
}
