// Cache replacement policies over i64 keys: S3-FIFO
// (guest/lib/container/s3fifo.mlir) and SIEVE (guest/lib/container/
// sieve.mlir).
module {
  // S3-FIFO queues, indexed by @s3fifo::@q (an index slot's location
  // records the queue as index + 1, so location 0 marks a free slot).
  layout.const @S3_SMALL = 0
  layout.const @S3_MAIN = 1
  layout.const @S3_GHOST = 2

  // One FIFO ring of {key, value} entries (@s3_ent).
  layout.struct @s3_queue expect_size 32 {
    layout.field @ring : !llvm.ptr       // cap entries
    layout.field @head : i64             // oldest entry's slot
    layout.field @cnt : i64              // entries (the ghost ring counts dead ones)
    layout.field @cap : i64
  }
  layout.struct @s3fifo expect_size 136 {
    layout.field @cap : i64              // S + M capacity
    layout.field @q : @s3_queue count 3  // small, main, ghost
    layout.field @index : !llvm.ptr      // slots x @s3_ent {key, location}
    layout.field @mask : i64             // slots - 1
    layout.field @evfn : !llvm.ptr       // eviction callback fn(ctx, key), null none
    layout.field @evctx : !llvm.ptr
  }
  // A ring entry {key, frequency (S, M) or alive flag (G)}, and an index
  // slot {key, location = (queue + 1) << 56 | ring slot}.
  layout.struct @s3_ent expect_size 16 {
    layout.field @key : i64
    layout.field @val : i64
  }

  // SIEVE instance and its nodes (linked by slot index, -1 none).
  layout.struct @sieve expect_size 72 {
    layout.field @cap : i64
    layout.field @cnt : i64              // resident keys
    layout.field @nodes : !llvm.ptr      // cap x @sieve_node
    layout.field @head : i64             // newest node, -1 when empty
    layout.field @tail : i64             // oldest node, -1 when empty
    layout.field @hand : i64             // next eviction candidate, -1: the tail
    layout.field @index : !llvm.ptr      // hashmap key -> slot
    layout.field @evfn : !llvm.ptr       // eviction callback fn(ctx, key), null none
    layout.field @evctx : !llvm.ptr
  }
  layout.struct @sieve_node expect_size 32 {
    layout.field @key : i64
    layout.field @visited : i64          // read and written atomically (sieve_flag)
    layout.field @older : i64
    layout.field @newer : i64
  }
}
