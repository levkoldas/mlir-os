// Range set records (lib/container/rangetree.mlir).
module {
  // Overflow policies: what an insertion does when the set holds `limit`
  // ranges (or the array cannot grow) and needs one more.
  layout.const @RT_MERGE = 0  // join the two closest neighbours (over-approximates)
  layout.const @RT_DROP = 1   // discard the lowest range
  layout.const @RT_FAIL = 2   // refuse: the operation returns -1, set unchanged

  // Ranges [lo_i, hi_i), i < count, sorted: @los and @his point into one
  // allocation of 2 x cap i64 (@his = @los + cap).
  layout.struct @rangetree expect_size 48 {
    layout.field @los : !llvm.ptr     // cap x i64, ascending
    layout.field @his : !llvm.ptr     // cap x i64, ascending
    layout.field @count : i64
    layout.field @cap : i64           // allocated entries
    layout.field @limit : i64         // most entries the set may hold
    layout.field @policy : i64        // RT_MERGE | RT_DROP | RT_FAIL
  }
}
