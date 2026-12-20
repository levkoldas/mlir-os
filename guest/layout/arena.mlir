// Region arena records (guest/mm/arena.mlir).
module {
  // Arena object: the newest chunk and the logical position of the next
  // free byte (positions run on across chunks; a mark is a position).
  layout.struct @arena expect_size 48 {
    layout.field @chunk : !llvm.ptr     // newest chunk, null before the first allocation
    layout.field @pos : i64
    layout.field @min_chunk : i64       // data bytes of an ordinary chunk
    layout.field @lock : i32            // owner updates vs the shrinker
    layout.field @link : @ilist_node    // registry of live arenas
  }
  // Chunk header; its data bytes follow it.
  layout.struct @arena_chunk expect_size 32 {
    layout.field @prev : !llvm.ptr      // older chunk
    layout.field @start : i64           // logical position of data byte 0
    layout.field @cap : i64             // data bytes
    layout.field @pad : i64
  }
  // Asynchronous arena plans (guest/mm/aarena.mlir).
  layout.const @AA_MAX_BUFS = 16
  layout.const @AA_MAX_INST = 64
  layout.struct @aa_plan expect_size 408 {
    layout.field @nbufs : i64
    layout.field @k : i64               // instances
    layout.field @size : i64            // bytes per instance
    layout.field @base : !llvm.ptr      // k instances, one allocation
    layout.field @free : i64            // bit i: instance i is free
    layout.field @cancelled : i64
    layout.field @peak : i64            // most instances in use at once
    layout.field @waits : i64           // acquisitions that had to wait
    layout.field @space : @wait         // signalled when one comes free
    layout.field @gate : @mutex         // one acquirer waits on space
    layout.field @off : i64 count 16    // per buffer: offset, bytes
    layout.field @len : i64 count 16
  }
}
