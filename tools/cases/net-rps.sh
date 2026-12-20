# Software receive steering (net/steer.mlir) on QEMU's user network: one
# queue pair, four CPUs, and net.rps_us=0 so steering is always on.  The
# guest opens TCP connections to the host's "he" service
# (tools/netpeer.py) from distinct ports; their flow groups are spread
# over the CPUs' receive tasks by jump hashing, so packets must be handed
# off to and processed on other CPUs.  tools/udp_echo_probe.py reaches the
# guest's UDP echo service through a hostfwd rule, a UDP flow through the
# same steering.
requires_tests=(test_net_rps_handoff test_net_udp_echo)
ports=(udp:echo both:dns udp:ntp tcp:he)
boot_args=(net.rps_us=0)
qemu_args() {
  printf '%s\n' -netdev "user,id=n0,hostfwd=udp:127.0.0.1:${PORT[echo]}-:7" \
    -device virtio-net-pci,netdev=n0
}
helper() {
  python3 tools/netpeer.py serve --dns "${PORT[dns]}" --ntp "${PORT[ntp]}" \
    --he "${PORT[he]}" > "$W/servers.log" 2>&1 &
  wait_ready "$W/servers.log" 30 $! || return 1
  python3 tools/udp_echo_probe.py 127.0.0.1 "${PORT[echo]}"
}
check() {
  helper_wait && grep -q '^udp_echo_probe: ok' "$HLOG"
}
