// virtio-gpio records (virtio/gpio.mlir), virtio 1.2 §5.18; little-endian
// multi-byte fields.
module {
  // Device configuration (§5.18.4).
  layout.struct @virtio_gpio_config expect_size 8 {
    layout.field @ngpio : i16
    layout.field @padding : i16
    layout.field @gpio_names_size : i32
  }

  // struct virtio_gpio_request, device-readable.
  layout.struct @gpio_request expect_size 8 {
    layout.field @type : i16            // GET_NAMES 1 .. IRQ_TYPE 6
    layout.field @gpio : i16
    layout.field @value : i32
  }

  // struct virtio_gpio_response, device-writable (GET_NAMES: status, then
  // the names from @value on).
  layout.struct @gpio_response expect_size 2 {
    layout.field @status : i8           // OK 0, ERR 1
    layout.field @value : i8
  }

  // Per-line interrupt buffer: struct virtio_gpio_irq_request {le16 gpio}
  // (device-readable), then struct virtio_gpio_irq_response {u8 status}
  // (device-writable).
  layout.struct @gpio_irq_buf expect_size 4 {
    layout.field @gpio : i16
    layout.field @status : i8           // INVALID 0, VALID 1
    layout.field @pad : i8
  }

  // gpio_debounce state, caller-owned.
  layout.struct @gpio_debounce_state expect_size 16 {
    layout.field @output : i64
    layout.field @candidate : i32
    layout.field @run : i32
  }
}
