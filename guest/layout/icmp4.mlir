// ICMPv4 echo waiters (guest/net/icmp4.mlir): one slot per pending
// icmp4_ping in the global @pings, claimed by a CAS on @used, its other
// fields under its own @lock.
module {
  layout.const @ICMP4_PINGS = 8

  layout.struct @icmp4_ping expect_size 64 {
    layout.field @used : i64
    layout.field @id : i64
    layout.field @seq : i64
    layout.field @data : !llvm.ptr     // request data (compared with the reply)
    layout.field @len : i64
    layout.field @result : i64         // -1 while open, -2 closed, else length | -EIO
    layout.field @wait : !llvm.ptr     // waiter's wait object
    layout.field @lock : i32           // IRQ-safe spinlock of the slot
    layout.field @pad0 : i32
  }

  layout.struct @icmp4_ping_table expect_size 512 {
    layout.field @slot : @icmp4_ping count @ICMP4_PINGS
  }
}
