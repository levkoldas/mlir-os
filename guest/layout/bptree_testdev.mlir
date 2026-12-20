// B+tree test records (guest/test/store/bptree_test.mlir): the in-RAM fake
// device and the scan/walk checker contexts.
module {
  // Fake device; ops is the callback table handed to bpt_init.
  layout.struct @tb_dev expect_size 96 {
    layout.field @slots : !llvm.ptr     // 4096 pointers: copies of written images
    layout.field @flags : !llvm.ptr     // 4096 x i64: bit 0 written, bit 1 released
    layout.field @next : i64            // last slot handed out
    layout.field @errors : i64
    layout.field @releases : i64
    layout.field @writes : i64
    layout.field @reads : i64
    layout.field @cap : i64             // slot capacity
    layout.field @ops : @bpt_ops
  }

  // Scan checker context.
  layout.struct @tb_scan expect_size 128 {
    layout.field @count : i64
    layout.field @prev : i64 count 3    // previous key
    layout.field @has : i64             // previous key valid
    layout.field @errors : i64
    layout.field @state : !llvm.ptr     // per index k1: 0 absent, 1 + value tag; or null
    layout.field @vsize : i64
    layout.field @stop : i64            // stop after this many entries (0 never)
    layout.field @stopv : i64           // stop value
    layout.field @slen : i64            // state length
    layout.field @k2 : i64              // expected k2
    layout.field @lo0 : i64             // allowed k0 range
    layout.field @hi0 : i64
    layout.field @pad : i64 count 2
  }

  // Byte-key scan checker context (test_bptree_vkeys): the model (keys at
  // a 256-byte stride, their lengths, per key 0 absent or 1 + value tag),
  // counters, the previous key and the allowed range (hi null: none).
  layout.struct @tb_vscan expect_size 96 {
    layout.field @keys : !llvm.ptr
    layout.field @klens : !llvm.ptr
    layout.field @state : !llvm.ptr
    layout.field @n : i64
    layout.field @count : i64
    layout.field @errors : i64
    layout.field @prev : !llvm.ptr      // 256-byte buffer
    layout.field @prevlen : i64         // -1: no previous key
    layout.field @lo : !llvm.ptr
    layout.field @lolen : i64
    layout.field @hi : !llvm.ptr
    layout.field @hilen : i64
  }

  // Node walk context.
  layout.struct @tb_walk expect_size 64 {
    layout.field @nodes : i64
    layout.field @lo : i64              // address range [lo, hi)
    layout.field @hi : i64
    layout.field @inrange : i64         // nodes in that range
    layout.field @pad : i64 count 4
  }
}
