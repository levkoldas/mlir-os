# Two sockets of two cores with two threads, one NUMA node per socket; all
# seven APs came up in parallel with MADT-order logical ids and nodes
# (test_cpu_bringup); the topology the guest detected
# (test_topology_detected) must match.
suite=full
requires_tests=(test_topology_detected test_mm_stress test_work_spawn_on test_cpu_bringup test_rcu_cb_percpu
  test_irq_count_percpu test_irq_vector_concurrent test_pressure_parallel)
case_env() { printf '%s\n' CPUS=8,sockets=2,cores=2,threads=2; }
qemu_args() {
  printf '%s\n' -device virtio-rng-pci \
    -object memory-backend-ram,id=ram0,size=512M \
    -object memory-backend-ram,id=ram1,size=512M \
    -numa node,nodeid=0,cpus=0-3,memdev=ram0 -numa node,nodeid=1,cpus=4-7,memdev=ram1 \
    -numa dist,src=0,dst=1,val=20 -numa dist,src=1,dst=0,val=20
}
check() {
  topo_expect 'topology: smt 1 llc 2 package 2 nodes 2' \
    'topology: cpu 2 apic 2 core 1 llc 0 pkg 0 node 0' \
    'topology: cpu 5 apic 5 core 2 llc 1 pkg 1 node 1' \
    'topology: order 0: 1 2 3 4 5 6 7' 'topology: order 5: 4 6 7 0 1 2 3'
}
# topo_expect LINE...: every LINE appears verbatim in the log.
topo_expect() {
  local l
  for l in "$@"; do
    grep -aqxF "$l" "$LOG" || { echo "missing '$l'"; return 1; }
  done
}
