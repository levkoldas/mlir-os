# QEMU's user network with tools/tcp_peer.py on the host (see
# guest/test/net/tcp_host_test.mlir): the guest connects to the host's
# control port, echoes 1 MiB and then sends 1 GiB to the host's sink (port "sink") and gets 64 MiB back.  The UDP echo prober runs
# alongside through a hostfwd rule (port "echo").
timeout=300
requires_tests=(test_tcp_host_peer test_net_udp_echo)
ports=(tcp:ctrl tcp:sink udp:echo)
qemu_args() {
  printf '%s\n' -netdev "user,id=n0,hostfwd=udp:127.0.0.1:${PORT[echo]}-:7" \
    -device virtio-net-pci,netdev=n0
}
helper() { tcp_bulk_peer --udp "${PORT[echo]}"; }
check() {
  helper_wait && cat "$HLOG" &&
    grep -q '^tcp_peer: bulk ok' "$HLOG" && grep -q '^udp_echo_probe: ok' "$HLOG"
}
