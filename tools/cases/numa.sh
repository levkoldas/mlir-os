# Two NUMA nodes of two CPUs each; every AP came up with its MADT-order
# logical id and node (test_cpu_bringup); the topology the guest detected
# (test_topology_detected) must match this layout (one socket, four cores,
# two nodes); test_sched_steal_nodes checks the per-node stealable counts
# that guide work stealing across the two nodes.  3 GiB per node, so
# boot RAM (with the PCI hole below 4 GiB) spans 32 chunks of 256 MiB:
# test_phys_deferred checks the 31 chunks phys_init_deferred initialised
# in parallel and prints their summed cycles against the elapsed ones.
suite=full
requires_tests=(test_topology_detected test_mm_stress test_sched_steal_nodes test_cpu_bringup test_phys_deferred test_mm_lookups test_tlsf_remote test_slab_nodes)
case_env() { printf '%s\n' MEM=6G; }
qemu_args() {
  mem_backend ram0 3G
  mem_backend ram1 3G
  printf '%s\n' -numa node,nodeid=0,cpus=0-1,memdev=ram0 -numa node,nodeid=1,cpus=2-3,memdev=ram1 \
    -numa dist,src=0,dst=1,val=20 -numa dist,src=1,dst=0,val=20
}
check() {
  topo_expect 'topology: smt 0 llc 2 package 2 nodes 2' \
    'topology: cpu 0 apic 0 core 0 llc 0 pkg 0 node 0' \
    'topology: cpu 3 apic 3 core 3 llc 0 pkg 0 node 1' \
    'topology: order 0: 1 2 3' 'topology: order 2: 3 0 1'
}
# topo_expect LINE...: every LINE appears verbatim in the log.
topo_expect() {
  local l
  for l in "$@"; do
    grep -aqxF "$l" "$LOG" || { echo "missing '$l'"; return 1; }
  done
}
