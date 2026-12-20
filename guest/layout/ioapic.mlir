// I/O APIC register window (io/ioapic.mlir; 82093AA datasheet §3.1):
// IOREGSEL selects the 32-bit register read and written through IOWIN.
module {
  layout.struct @ioapic_mmio expect_size 20 {
    layout.field @ioregsel : i32
    layout.field @pad : i32 count 3
    layout.field @iowin : i32
  }
}
