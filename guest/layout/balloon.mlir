// virtio-balloon records (virtio/balloon.mlir).
module {
  layout.const @BAL_CHUNK_PFNS = 1020
  // Inflate and deflate requests of 256 pages in flight per worker round,
  // one task each (virtio/balloon.mlir pipeline).  Measured
  // (test_balloon_host, case balloon, 4 vCPUs pinned to host CPUs 16-19
  // with SCHED_RR; times include the host's QMP reaction, 10 ms
  // polling): BAL_PIPE 1 (one request at a time, the earlier deflate)
  // inflate 59392 pages in 1637 ms, deflate 65536 pages in 684 ms;
  // BAL_PIPE 4 inflate 952 ms (1.72x), deflate 500 ms (1.37x).
  layout.const @BAL_PIPE = 4

  // One 4 KiB page of the frame number stack.
  layout.struct @bal_chunk expect_size 4096 {
    layout.field @next : !llvm.ptr      // next (older) chunk
    layout.field @count : i64           // frame numbers held
    layout.field @pfn : i32 count @BAL_CHUNK_PFNS
  }

  // Device configuration space (§5.5.4), little endian.
  layout.struct @bal_cfg expect_size 16 {
    layout.field @num_pages : i32       // host target
    layout.field @actual : i32          // written by the driver
    layout.field @free_page_hint_cmd_id : i32   // FREE_PAGE_HINT
    layout.field @poison_val : i32      // PAGE_POISON, written by the driver
  }

  // Statistic record (§5.5.6.3): packed {le16 tag, le64 val}; val is
  // unaligned, so it is four i16 halves accessed as one unaligned le64.
  layout.struct @bal_stat expect_size 10 {
    layout.field @tag : i16
    layout.field @val : i16 count 4
  }

  // The statistics buffer: MEMFREE, MEMTOT, AVAIL.
  layout.struct @bal_stats expect_size 30 {
    layout.field @stat : @bal_stat count 3
  }
}
