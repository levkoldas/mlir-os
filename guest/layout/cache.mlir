// Unified chunk cache records (guest/store/cache.mlir).
module {
  // Cache shard: consecutive shards in one page-aligned block (cache_init),
  // each on 64-byte boundaries.  Line 0 is read by lock-free hits and
  // written only when the index is replaced; the other three are the lock
  // and what it guards.
  layout.struct @cache_shard expect_size 256 {
    layout.field @idx : !llvm.ptr       // key index (@cache_idx), RCU-published
    layout.field @stripes : !llvm.ptr   // access rings (@cache_stripe each)
    layout.field @pad0 : i64 count 6
    layout.field @lock : i64            // i32 spinlock (i64 slot)
    layout.field @pol : !llvm.ptr       // policy instance (W-TinyLFU: main SIEVE)
    layout.field @win : !llvm.ptr       // W-TinyLFU window SIEVE, null otherwise
    layout.field @policy : i64          // @CACHE_* of @pol / @win
    layout.field @entries : i64         // buffers held
    layout.field @bytes : i64           // chunk bytes held (sum of len)
    layout.field @cap : i64             // capacity in chunks
    layout.field @head : !llvm.ptr      // first buffer of the shard's list
    layout.field @misses : i64
    layout.field @evicts : i64          // buffers detached by policy evictions
    layout.field @sketch : !llvm.ptr    // TinyLFU frequency sketch (lib/container/tinylfu)
    layout.field @rejects : i64         // candidates W-TinyLFU kept out of the main segment
    layout.field @ghost : !llvm.ptr     // ghost ring: the last @gcap evicted keys
    layout.field @ghm : !llvm.ptr       // hash map ghost key -> push sequence
    layout.field @gseq : i64            // ghost pushes so far
    layout.field @gcap : i64            // ghost ring capacity (= @cap)
    layout.field @ghits : i64           // misses on keys in the ghost ring
    layout.field @est_sum : i64         // sum of the sketch estimate over accesses
    layout.field @freq_misses : i64     // misses whose estimate was >= 2
    layout.field @dup_avoided : i64     // puts not stored: content resident under another key
    layout.field @dup_hits : i64        // misses served from a same-content chunk (atomic)
    layout.field @pinned : i64          // pinned buffers kept out of the policy
    layout.field @limbo : !llvm.ptr     // buffers detached under this hold (chained by @next)
    layout.field @idx_old : !llvm.ptr   // index tables replaced under this hold (by @next)
  }

  // Fingerprint index shard (cache_put / cache_get_fp): content fingerprint
  // word 0 -> key of the resident chunk with that content.  As many as
  // there are shards, right after the shard array.
  layout.struct @cache_fpx expect_size 64 {
    layout.field @lock : i64            // i32 spinlock, nested inside shard locks
    layout.field @hm : !llvm.ptr
    layout.field @pad : i64 count 6
  }

  // Key index of a shard: open addressing over 2^k slots (mask = 2^k - 1)
  // of buffer addresses, 0 empty, 1 deleted; @used counts both kinds of
  // occupied slots and stays below 3/4 of them.
  layout.struct @cache_idx expect_size 32 {
    layout.field @mask : i64
    layout.field @live : i64            // buffers indexed
    layout.field @used : i64            // buffers + tombstones
    layout.field @next : !llvm.ptr      // chain of retired tables
  }
  layout.const @CACHE_IDX_DEL = 1

  // Access ring of one stripe (Caffeine's BoundedBuffer): producers claim
  // cell @tail by CAS and publish it with its sequence (position + 1); the
  // shard lock holder consumes from @head.  The producers' line, the
  // consumer's line, then @CACHE_RING cells {sequence, key}.
  layout.struct @cache_stripe expect_size 384 {
    layout.field @tail : i64
    layout.field @hits : i64            // hits recorded through this stripe
    layout.field @pad0 : i64 count 6
    layout.field @head : i64
    layout.field @pad1 : i64 count 7
    layout.field @cell : i64 count 32
  }
  layout.const @CACHE_RING = 16
  layout.const @CACHE_STRIPES_MAX = 8

  // Per-shard result of a parallel capacity or policy change: what the
  // shard task detached or replaced, freed after the grace period.
  layout.struct @cache_cslot expect_size 96 {
    layout.field @chain : !llvm.ptr     // detached buffers (by @next)
    layout.field @n : i64               // how many
    layout.field @done : i64            // 1 rebuilt or resized
    layout.field @policy : i64          // kind of @pol / @win
    layout.field @pol : !llvm.ptr
    layout.field @win : !llvm.ptr
    layout.field @idx : !llvm.ptr       // replaced index tables (by @next)
    layout.field @sketch : !llvm.ptr
    layout.field @ghost : !llvm.ptr
    layout.field @ghm : !llvm.ptr
    layout.field @pad : i64 count 2
  }
  // A parallel shard task handles at least this many entries (capacity
  // for rebuilds) - see the module header of store/cache.mlir.
  layout.const @CACHE_PAR_ENTRIES = 16384

  // Replacement policies (cache_set_policy).
  layout.const @CACHE_S3FIFO = 0
  layout.const @CACHE_SIEVE = 1
  layout.const @CACHE_TINYLFU = 2
  // W-TinyLFU window: capacity / @CACHE_WINDOW_DIV chunks (at least 1).
  layout.const @CACHE_WINDOW_DIV = 100

  // In-flight chunk load (store/extent.mlir coalescing): concurrent misses
  // of one key wait for the first reader's device read and decode.
  layout.struct @xload expect_size 80 {
    layout.field @next : !llvm.ptr      // bucket chain
    layout.field @key : i64
    layout.field @holders : i64         // leader + joined readers not yet done
    layout.field @joined : i64          // readers that joined
    layout.field @data : !llvm.ptr      // the decoded chunk (a cache buffer) or null
    layout.field @result : i64          // logical length | -errno
    layout.field @wait : @wait          // signalled with @result
  }
  layout.const @XLOAD_BUCKETS = 16

  // Chunk buffer header (alloc_var(80 + len)); the chunk bytes follow.
  layout.struct @cache_buf expect_size 80 {
    layout.field @len : i64             // chunk length
    layout.field @key : i64             // fixed before the buffer is indexed
    layout.field @next : !llvm.ptr      // shard list; retire chain once detached
    layout.field @prev : !llvm.ptr
    layout.field @seg : i64             // W-TinyLFU: 0 window, 1 main; -1 never resident
    layout.field @fp : i64 count 2      // content fingerprint, (0, 0) = none
    layout.field @refs : i64            // residency (1) + readers' views
    layout.field @pin : i64             // pinned until (monotonic ns), 0 none
    layout.field @vis : !llvm.ptr       // the key's SIEVE visited word, null none
  }
  // @cache_buf::@seg of a pinned buffer its policy let go (cache_tick
  // evicts it once the pin expires); at most a shard's capacity / 2.
  layout.const @CACHE_SEG_PINNED = 2
}
