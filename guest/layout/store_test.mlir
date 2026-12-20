// Store test records (guest/test/store/util.mlir, store_test.mlir).
module {
  // Reference audit context of stt_refcheck.
  layout.struct @stt_rc expect_size 40 {
    layout.field @map : !llvm.ptr       // hash map eid -> names
    layout.field @mismatches : i64
    layout.field @extents : i64
    layout.field @matched : i64
    layout.field @named : i64           // distinct extents in @map
  }

  // Parallel test worker context (store_test.mlir).
  layout.struct @stt_worker expect_size 64 {
    layout.field @store : !llvm.ptr
    layout.field @index : i64
    layout.field @ids : i64             // id array address (32 per worker)
    layout.field @result : i64
    layout.field @pad : i64 count 4
  }

  // Concurrency test worker context (par_test.mlir).
  layout.struct @stp_worker expect_size 64 {
    layout.field @store : !llvm.ptr
    layout.field @sh0 : !llvm.ptr       // shard locked first
    layout.field @sh1 : !llvm.ptr       // shard locked inside sh0, or null
    layout.field @shared : !llvm.ptr    // shared counters / publication slot
    layout.field @iters : i64
    layout.field @mode : i64
    layout.field @result : i64
    layout.field @pad : i64
  }
}
