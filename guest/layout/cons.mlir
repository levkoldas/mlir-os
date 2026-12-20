// virtio-console records (guest/io/cons.mlir): the driver's port object and
// the control message wire format (virtio 1.2 §5.3.6.2).
module {
  layout.struct @cons_port expect_size 192 {
    layout.field @rxq : !llvm.ptr
    layout.field @txq : !llvm.ptr
    layout.field @flags : i64           // ADDED 1, CONSOLE 2, HOST_OPEN 4, GUEST_OPEN 8, REMOVED 16, NAMED 32
    layout.field @recq : !llvm.ptr      // receive completion records (io/compq.mlir)
    layout.field @rows : i64
    layout.field @cols : i64
    layout.field @name_len : i64
    layout.field @name : i8 count 64    // 63 bytes + NUL
    layout.field @rx_bytes : i64
    layout.field @tx_bytes : i64
    layout.field @part_buf : !llvm.ptr  // partly read receive buffer
    layout.field @part_off : i64        // its read offset
    layout.field @part_len : i64        // its length
    layout.field @pad : i64 count 4
  }

  // struct virtio_console_control {le32 id; le16 event; le16 value}
  layout.struct @cons_ctrl expect_size 8 {
    layout.field @id : i32
    layout.field @event : i16
    layout.field @value : i16
  }

  // RESIZE message: header + {le16 cols, le16 rows}.
  layout.struct @cons_ctrl_resize expect_size 12 {
    layout.field @hdr : @cons_ctrl
    layout.field @cols : i16
    layout.field @rows : i16
  }
}
