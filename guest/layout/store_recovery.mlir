// Records of the store crash/recovery test (guest/test/store/recovery_test):
// object payload header, the writer's tables and the acks disk image.
module {
  // Leading words of every object payload the test writes.
  layout.struct @rt_payload expect_size 16 {
    layout.field @version : i64
    layout.field @id : i64
  }
  // Writer table entry and acks-disk record: an acknowledged version.
  layout.struct @rt_ack expect_size 16 {
    layout.field @id : i64
    layout.field @version : i64
  }
  // Writer's live snapshot table entry.
  layout.struct @rt_snap expect_size 24 {
    layout.field @snap : i64
    layout.field @id : i64
    layout.field @version : i64
  }
  // Acks-disk snapshot record; state 0 must hold the version, 1 the
  // version or nothing, 2 nothing.
  layout.struct @rt_snapck expect_size 32 {
    layout.field @snap : i64
    layout.field @id : i64
    layout.field @version : i64
    layout.field @state : i64
  }
  // Acks-disk header; @rt_ack records follow, then @rt_snapck records.
  layout.struct @rt_acks expect_size 16 {
    layout.field @n : i64
    layout.field @nsnaps : i64
  }
}
