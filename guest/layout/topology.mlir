// Topology description (guest/sched/topology.mlir), also built
// synthetically by the unit test.
module {
  layout.struct @topo_desc expect_size 1576 {
    layout.field @n : i64               // CPUs
    layout.field @smt_shift : i64
    layout.field @llc_shift : i64
    layout.field @pkg_shift : i64
    layout.field @slit_nodes : i64      // SLIT node count
    layout.field @apic : i64 count 64
    layout.field @node : i64 count 64
    layout.field @slit : i64 count 64   // row-major, at most 8 x 8
  }
}
