// Store transaction records (guest/store/txn.mlir).
module {
  // Transaction handle.
  layout.struct @txn expect_size 40 {
    layout.field @store : !llvm.ptr
    layout.field @ops : !llvm.ptr       // @txn_op array
    layout.field @count : i64
    layout.field @cap : i64
    layout.field @mask : i64            // participating shards
  }

  // Queued operation.
  layout.struct @txn_op expect_size 48 {
    layout.field @kind : i64            // 1 write 2 create 3 delete 4 coll put 5 coll delete
                                        // 6 index put 7 index delete 8 snapshot cut
                                        // 9 name put 10 name delete
    layout.field @shard : i64
    layout.field @a : i64               // oid / collection / directory
    layout.field @b : i64               // offset / key / named oid
    layout.field @c : i64               // data or name (pointer bits) / oid
    layout.field @len : i64
  }
}
