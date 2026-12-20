// Per-CPU counter blocks (core/pcpuctr.mlir).  A block of n counters is
// ceil(n / PCPU_CTR_LANES) groups; group g holds one 64-byte line per CPU
// (MAX_CPUS of them), so counter f of CPU c lives at
//   ((f / PCPU_CTR_LANES) * MAX_CPUS + c) * size(@pcpu_ctr_line)
//     + (f mod PCPU_CTR_LANES) * 8
// and no two CPUs ever write the same cache line.
module {
  layout.const @PCPU_CTR_LANES = 8
  layout.struct @pcpu_ctr_line align 64 expect_size 64 {
    layout.field @v : i64 count @PCPU_CTR_LANES
  }
}
