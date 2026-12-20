// Swiss-table hash map (guest/lib/container/hashmap.mlir).
module {
  layout.const @HM_GROUP = 16        // slots per group (one SSE2 vector of tags)
  layout.const @HM_MIGRATE = 2       // old groups migrated per put / del
  layout.const @HM_BATCH = 8         // keys hashed and prefetched together

  // Instance.  A table block holds `groups` groups of 272 bytes: 16
  // control bytes, the 16 keys, then the 16 values.
  layout.struct @hm expect_size 64 {
    layout.field @tab : !llvm.ptr      // current table
    layout.field @groups : i64         // its groups, a power of two
    layout.field @used : i64           // its full and deleted slots
    layout.field @len : i64            // live entries in both tables
    layout.field @old : !llvm.ptr      // table being migrated, null when none
    layout.field @old_groups : i64
    layout.field @cursor : i64         // next old group to migrate
    layout.field @pad : i64
  }
}
