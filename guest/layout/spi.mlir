// virtio-spi records (virtio/spi.mlir), as in Linux
// include/uapi/linux/virtio_spi.h; little-endian multi-byte fields.
module {
  // Request head, device-readable.
  layout.struct @spi_transfer_head expect_size 32 {
    layout.field @chip_select_id : i8
    layout.field @bits_per_word : i8
    layout.field @cs_change : i8
    layout.field @tx_nbits : i8
    layout.field @rx_nbits : i8
    layout.field @reserved : i8 count 3
    layout.field @mode : i32            // CPHA 1, CPOL 2, CS_HIGH 4, LSB_FIRST 8, LOOP 16
    layout.field @freq : i32
    layout.field @word_delay_ns : i32
    layout.field @cs_setup_ns : i32
    layout.field @cs_delay_hold_ns : i32
    layout.field @cs_change_delay_inactive_ns : i32
  }

  // Device configuration, copied at probe.
  layout.struct @virtio_spi_config expect_size 32 {
    layout.field @cs_max_number : i8
    layout.field @cs_change_supported : i8
    layout.field @tx_nbits_supported : i8   // DUAL 1, QUAD 2, OCTAL 4
    layout.field @rx_nbits_supported : i8
    layout.field @bits_per_word_mask : i32  // bit n-1: n bits; 0 any
    layout.field @mode_func_supported : i32
    layout.field @max_freq_hz : i32         // 0 no limit
    layout.field @max_word_delay_ns : i32
    layout.field @max_cs_setup_ns : i32
    layout.field @max_cs_hold_ns : i32
    layout.field @max_cs_inactive_ns : i32
  }
}
