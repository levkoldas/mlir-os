// x86-64 descriptor tables (Intel SDM vol. 3A 3.5.1, 6.14.1, 7.7) and the
// records guest/core/idt.mlir builds them from.
module {
  // Memory types (Intel SDM vol. 3A 11.12).  IA32_PAT (MSR 0x277) holds
  // Linux's layout on every CPU (core/cpu.mlir pat_cpu_init): PA0 WB, PA1
  // WC, PA2 UC-, PA3 UC, PA4 WB, PA5 WP, PA6 UC-, PA7 WT.  A MEMTYPE_*
  // value is the PAT index a leaf selects: bit 0 PWT, bit 1 PCD, bit 2 the
  // PAT bit (mm/paging.mlir paging_map).
  layout.const @MSR_PAT = 631
  layout.const @PAT_LINUX = 290206224317088006   // 0x0407050600070106
  layout.const @MEMTYPE_WB = 0
  layout.const @MEMTYPE_WC = 1        // PWT
  layout.const @MEMTYPE_UC = 3        // PCD | PWT
  layout.const @MEMTYPE_WT = 7        // PAT | PCD | PWT: 4 KiB leaves only
  // Section r0_isr record emitted per interrupt stub (LowerNative.cpp).
  layout.struct @isr_rec expect_size 24 {
    layout.field @vector : i64
    layout.field @stub : i64
    layout.field @ist : i64
  }
  // 64-bit interrupt gate.
  layout.struct @idt_gate expect_size 16 {
    layout.field @lo : i64
    layout.field @hi : i64
  }
  // LGDT/LIDT operand: 16-bit limit, unaligned 64-bit base.
  layout.struct @desc_ptr expect_size 10 {
    layout.field @limit : i16
    layout.field @base : i8 count 8
  }
  // 64-bit TSS; RSPn and ISTn are 64-bit values at 4-byte alignment.
  layout.struct @tss expect_size 104 {
    layout.field @reserved0 : i32
    layout.field @rsp : i32 count 6
    layout.field @reserved1 : i32 count 2
    layout.field @ist : i32 count 14    // IST1..IST7, two words each
    layout.field @reserved2 : i32 count 2
    layout.field @reserved3 : i16
    layout.field @iopb : i16
  }
  // Per-CPU GDT {null, code64 0x08, data 0x10, TSS 0x18 (two slots)}, its
  // GDTR and the TSS.
  layout.struct @cpu_tables expect_size 256 {
    layout.field @gdt : i64 count 6
    layout.field @gdtr : @desc_ptr
    layout.field @pad0 : i8 count 70
    layout.field @tss : @tss
    layout.field @pad1 : i8 count 24
  }
}
