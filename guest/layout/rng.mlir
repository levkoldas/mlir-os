// Per-CPU generator state of crypto/rng.mlir (one per logical CPU, two
// cache lines so neighbouring CPUs never share one).
module {
  layout.struct @rng_cpu expect_size 128 {
    layout.field @key : i8 count 32       // ChaCha20 key (fast-key-erasure)
    layout.field @since : i64             // output bytes since the reseed
    layout.field @at_ns : i64             // monotonic time of the reseed
    layout.field @seeded : i64            // 0 until the first seed
    layout.field @reseeds : i64           // reseed count
    layout.field @gen : i64               // VM generation it was seeded in
    layout.field @pad : i64 count 7
  }
}
