// PVH boot ABI (xen/include/public/arch-x86/hvm/start_info.h).
module {
  layout.const @HVM_START_MAGIC = 862897528   // 0x336ec578
  layout.struct @hvm_start_info expect_size 56 {
    layout.field @magic : i32
    layout.field @version : i32
    layout.field @flags : i32
    layout.field @nr_modules : i32
    layout.field @modlist_paddr : i64
    layout.field @cmdline_paddr : i64
    layout.field @rsdp_paddr : i64
    layout.field @memmap_paddr : i64
    layout.field @memmap_entries : i32
    layout.field @reserved : i32
  }
  // hvm_memmap_table_entry (E820 types).
  layout.struct @memmap_entry expect_size 24 {
    layout.field @addr : i64
    layout.field @size : i64
    layout.field @type : i32
    layout.field @reserved : i32
  }
  // AP startup page (native.ap_trampoline in guest/boot/ap.mlir, SIPI
  // vector 0x07): the trampoline code, then the CR3 and the stack top of
  // every AP the BSP leaves for it, indexed by xAPIC id (LowerNative.cpp
  // apTrampolineAsm reads base + 0x7F0 and base + 0x800 + 8 * apic id).
  layout.const @AP_TRAMPOLINE = 28672       // 0x7000
  layout.const @AP_APIC_IDS = 256           // xAPIC ids are 8 bits
  // Bring-up state of an xAPIC id (guest/core/cpu.mlir @ap_state).
  layout.const @AP_KICKED = 1
  layout.const @AP_ARRIVED = 2
  layout.const @AP_ABANDONED = 3
  layout.struct @ap_page expect_size 4096 {
    layout.field @code : i8 count 2032
    layout.field @cr3 : i64
    layout.field @pad : i64
    layout.field @stack : i64 count @AP_APIC_IDS
  }
}
