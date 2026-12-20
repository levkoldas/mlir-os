// UART console output rings (guest/io/serial.mlir).
module {
  layout.const @SERIAL_RING = 4096     // bytes per CPU ring (power of two)
  layout.const @SERIAL_QUOTA = 128     // most bytes per console-lock hold
                                       // of the UART task
  layout.const @SERIAL_HOLD = 8192     // bytes of log records held while
                                       // the shell claims the console
  // A task's console line being built (io/serial.mlir putc), in its
  // @task: the line belongs to its writer wherever the writer runs.
  layout.const @SERIAL_LINE = 240      // bytes a line holds; a longer one
                                       // goes out in pieces of this size
  layout.struct @serial_line expect_size 256 {
    layout.field @len : i64
    layout.field @cont : i64            // 1 while the line is partly on the
                                        // wire (it outgrew @buf)
    layout.field @buf : i8 count 240
  }
}
