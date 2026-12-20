// ACPI SRAT affinity as collected by guest/acpi/acpi.mlir: proximity
// domains are numbered densely (0..MAX_NODES-1, first-seen order) while the
// SRAT is read, and CPUs are matched to MADT entries once every table has
// been parsed.
module {
  layout.const @SRAT_MAX_CPUS = 256
  layout.const @SRAT_MAX_MEM = 16

  // SRAT memory affinity range; `node` is the dense id.
  layout.struct @numa_mem expect_size 24 {
    layout.field @base : i64
    layout.field @len : i64
    layout.field @node : i64
  }

  layout.struct @numa_info expect_size 4584 {
    layout.field @ndom : i64                    // dense ids assigned
    layout.field @dom : i64 count @MAX_NODES    // proximity domain of each id
    layout.field @overflow : i64                // 1 + first domain past MAX_NODES, 0 if none
    layout.field @ncpu : i64
    layout.field @cpu_apic : i64 count @SRAT_MAX_CPUS
    layout.field @cpu_node : i64 count @SRAT_MAX_CPUS
    layout.field @nmem : i64
    layout.field @mem : @numa_mem count @SRAT_MAX_MEM
    layout.field @slit : i64                    // SLIT address, 0 when absent
  }
}
