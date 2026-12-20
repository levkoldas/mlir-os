// virtio-i2c records (virtio/i2c.mlir).
module {
  // Caller's message descriptor (i2c_transfer's array element).
  layout.struct @i2c_msg expect_size 16 {
    layout.field @addr : i16            // 7-bit target address
    layout.field @flags : i16           // I2C_MSG_READ 1
    layout.field @len : i32
    layout.field @buf : !llvm.ptr
  }

  // struct virtio_i2c_out_hdr (virtio 1.2 §5.16.6), device-readable.
  layout.struct @i2c_out_hdr expect_size 8 {
    layout.field @addr : i16            // le16, 7-bit address << 1
    layout.field @padding : i16
    layout.field @flags : i32           // le32, FAIL_NEXT bit 0, M_RD bit 1
  }
}
