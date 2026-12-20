// Attribute concurrency test records (guest/test/store/attrpar_test.mlir).
module {
  // One updater task: its objects (oids[0, nobj)), rounds of updates, the
  // workload (mode) and its first error.
  layout.struct @atp_worker expect_size 64 {
    layout.field @store : !llvm.ptr
    layout.field @tid : i64
    layout.field @oids : !llvm.ptr
    layout.field @nobj : i64
    layout.field @rounds : i64
    layout.field @mode : i64
    layout.field @result : i64
    layout.field @pad : i64
  }

  // One attr_select test predicate in test terms: kind (@atp_q), the
  // parameters p1, p2 and whether it starts an alternative.
  layout.struct @atp_q expect_size 32 {
    layout.field @kind : i64
    layout.field @p1 : i64
    layout.field @p2 : i64
    layout.field @alt : i64
  }
}
