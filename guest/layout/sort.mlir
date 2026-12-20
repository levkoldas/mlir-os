// Sorting (guest/lib/sort): size thresholds and the IPS4o records.
module {
  // sort_u64 uses radix sort from this many keys up (measured crossover
  // with pdqsort, guest/lib/sort/pdqsort.mlir).
  layout.const @SORT_RADIX_MIN = 512
  // IPS4o (guest/lib/sort/ips4o.mlir): log2 of the buckets per level (k),
  // block size in keys (b), keys per classification stripe at least (each
  // stripe is a task; fewer than two stripes: sort_u64), recursion levels
  // before sort_u64 takes every bucket.
  layout.const @IPS_LOG_K = 8
  layout.const @IPS_K = 256
  layout.const @IPS_BLOCK = 128
  layout.const @IPS_STRIPE_MIN = 65536
  layout.const @IPS_MAX_DEPTH = 4

  // One (sub)problem of sort_u64_par.  Arrays: tree[k] (Eytzinger decision
  // tree, entry 0 unused), split[k] (sorted padded splitters), bound[nb+1]
  // (bucket starts), bptr[nb * 8] (per bucket one cache line: the packed
  // write/read block pointers w << 32 | r, then the number of readers),
  // over[b] (the overflow block), ovh[nb * b] (each bucket's overhang,
  // saved before the cleanup), tasks[ntask] (@ips_task records), jobs
  // [nb] (@ips_job records) and handles[nb] (task handles).
  layout.struct @ips_ctx {
    layout.field @a : !llvm.ptr
    layout.field @n : i64
    layout.field @ntask : i64
    layout.field @nb : i64              // buckets: k, or 2k with equality buckets
    layout.field @eq : i64              // 1: equality buckets
    layout.field @nfull : i64           // full blocks after classification
    layout.field @phase : i64           // @ips_worker's phase
    layout.field @depth : i64
    layout.field @tree : !llvm.ptr
    layout.field @split : !llvm.ptr
    layout.field @bound : !llvm.ptr
    layout.field @bptr : !llvm.ptr
    layout.field @over : !llvm.ptr
    layout.field @ovh : !llvm.ptr
    layout.field @tasks : !llvm.ptr
    layout.field @jobs : !llvm.ptr
    layout.field @handles : !llvm.ptr
  }
  // One task of a phase: classification stripe [begin, end) whose full
  // blocks end at wend, per-bucket buffer fill cnt[nb] and full block
  // count full[nb], buffers buf[nb * b], two blocks for the permutation
  // (hand) and its cleanup buckets [blo, bhi).
  layout.struct @ips_task {
    layout.field @ctx : !llvm.ptr
    layout.field @id : i64
    layout.field @begin : i64
    layout.field @end : i64
    layout.field @wend : i64
    layout.field @cnt : !llvm.ptr
    layout.field @full : !llvm.ptr
    layout.field @buf : !llvm.ptr
    layout.field @hand : !llvm.ptr
    layout.field @blo : i64
    layout.field @bhi : i64
  }
  // A recursion job: buckets [lo, hi) of a ctx.
  layout.struct @ips_job expect_size 24 {
    layout.field @ctx : !llvm.ptr
    layout.field @lo : i64
    layout.field @hi : i64
  }
}
