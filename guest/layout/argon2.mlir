// Argon2id run of crypto/argon2.mlir (RFC 9106): the parameters every lane
// task reads, the pre-hash H0 and the table of memory chunks.
module {
  // The Argon2 version implemented (RFC 9106 §3.1: v = 0x13).
  layout.const @ARGON2_VERSION = 19
  // Segment length (blocks of 1 KiB per lane and slice) from which the
  // lanes of a slice are filled by parallel workers; shorter segments fill
  // lane after lane in the caller.  Measured with the persistent workers
  // (test_argon2id_bench, t = 3, p = 4, 4 vCPUs pinned to host E-cores
  // 16-19, all SCHED_RR, 3 boots; serial / parallel): seg 2 (m = 32 KiB)
  // 2.12, 2.53, 1.40; seg 8 2.70, 2.94, 2.75; seg 32 3.33, 2.83, 3.40;
  // seg 128 2.97, 2.97, 2.86; seg 512 3.87, 3.70, 3.80; seg 2048 3.61,
  // 3.88, 3.66; seg 4096 (the store's 64 MiB) 3.58, 3.40, 3.70.  The
  // parallel fill wins from the shortest possible segment (m >= 8p gives
  // seg >= 2), so the cutoff is 2: always parallel with W > 1.  (With a
  // fork/join per slice, seg 2 measured 0.75 and 32 MiB 2.19.)
  layout.const @ARGON2_PAR_MIN = 2

  layout.struct @a2_run expect_size 128 {
    layout.field @tab : !llvm.ptr        // chunk pointers, 2048 blocks (2 MiB) per chunk
    layout.field @q : i64                // lane length (blocks)
    layout.field @seg : i64              // segment length q / 4
    layout.field @mp : i64               // m' = 4p floor(m / 4p) blocks
    layout.field @t : i64                // passes
    layout.field @p : i64                // lanes
    layout.field @nw : i64               // workers W (lane groups)
    layout.field @bar : !llvm.ptr        // @a2_bar x 3: the slice barriers, by step mod 3
    layout.field @h0 : i8 count 64       // H0 (RFC 9106 §3.2 step 1)
  }

  // Barrier after step k (pass k / 4, slice k mod 4) of the W persistent
  // workers (crypto/argon2.mlir a2_arrive): arrivals counted in `count`,
  // released by signalling `obj`; one cache line each.
  layout.struct @a2_bar align 64 expect_size 64 {
    layout.field @count : i64
    layout.field @obj : @wait
  }
  // How long a worker that reached a slice barrier first spins for the
  // others before it blocks (ns).  The p segments of a slice are equal
  // work, so arrivals normally lie microseconds apart; a worker whose vCPU
  // the host preempted is waited for blocked, not spinning.
  layout.const @ARGON2_SPIN_NS = 50000

  // One worker: lanes [lo, hi) of every slice.
  layout.struct @a2_job expect_size 24 {
    layout.field @run : !llvm.ptr
    layout.field @lo : i64
    layout.field @hi : i64
  }
}
