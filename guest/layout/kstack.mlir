// Kernel-stack region (mm/paging.mlir): virtual addresses above every
// identity-mapped physical address (x86-64 identity maps end below 2^47),
// at PML4 slot 255.  KSTACK_SLOTS slots of KSTACK_SLOT_PAGES 4 KiB pages
// each: a stack of up to KSTACK_MAX bytes occupies the top of its slot and
// the pages below it stay unmapped, at least one guard page.
module {
  layout.const @KSTACK_BASE = 140187732541440
  layout.const @KSTACK_SLOTS = 4096
  layout.const @KSTACK_SLOT_PAGES = 17
  layout.const @KSTACK_MAX = 65536
  // Per-CPU slot magazines (mm/paging.mlir): rounds per magazine, full
  // magazines the depot keeps.
  layout.const @KSTACK_MAG_ROUNDS = 8
  layout.const @KSTACK_MAG_FULL = 4
}
