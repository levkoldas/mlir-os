# QEMU's user network with tools/tcp_peer.py on the host (see
# guest/test/net/tcp_host_test.mlir, mode "streams"): after the control
# connection's 1 MiB echo the guest sends 1 GiB in total to the host's sink
# (port "sink") on 4 concurrent connections, one task each, and the host
# sinks each on its own thread and checks every stream's SHA-256.  The UDP
# echo prober runs alongside through a hostfwd rule (port "echo").
requires_tests=(test_tcp_host_peer test_net_udp_echo)
ports=(tcp:ctrl tcp:sink udp:echo)
qemu_args() {
  printf '%s\n' -netdev "user,id=n0,hostfwd=udp:127.0.0.1:${PORT[echo]}-:7" \
    -device virtio-net-pci,netdev=n0
}
helper() { python3 tools/tcp_peer.py streams --streams 4 --ctrl "${PORT[ctrl]}" --sink "${PORT[sink]}" --udp "${PORT[echo]}"; }
check() {
  helper_wait && cat "$HLOG" &&
    grep -q '^tcp_peer: streams ok' "$HLOG" && grep -q '^udp_echo_probe: ok' "$HLOG"
}
