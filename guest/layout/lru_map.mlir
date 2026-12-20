// Sharded LRU map records (guest/lib/container/lru_map.mlir).
module {
  // Map: the shard count S and the shard pointers, which follow this
  // header in the same allocation.
  layout.struct @lru_map expect_size 16 {
    layout.field @nshards : i64
    layout.field @shards : !llvm.ptr       // S shard pointers
  }
  // One shard: its lock, key index and recency list over a slot array.
  layout.struct @lru_shard expect_size 80 {
    layout.field @lock : i32               // spinlock word (irq-safe)
    layout.field @pad : i32
    layout.field @index : !llvm.ptr        // hashmap key -> slot
    layout.field @cap : i64                // slots
    layout.field @val_size : i64           // value bytes per entry
    layout.field @stride : i64             // slot bytes: 32 + val_size rounded to 8
    layout.field @len : i64                // live entries
    layout.field @head : i64               // MRU slot, -1 none
    layout.field @tail : i64               // LRU slot, -1 none
    layout.field @free : i64               // free-list head, -1 none
    layout.field @slots : !llvm.ptr        // cap x stride bytes
  }
  // Slot header; the value bytes follow it.
  layout.struct @lru_slot expect_size 32 {
    layout.field @key : i64
    layout.field @prev : i64               // towards MRU, -1 none
    layout.field @next : i64               // towards LRU (free-list link), -1 none
    layout.field @expires : i64            // ns, 0 never
  }
}
