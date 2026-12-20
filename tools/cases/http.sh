# QEMU's user network with tools/tcp_peer.py on the host (see
# guest/test/net/tcp_host_test.mlir): the guest connects to the host's
# control port, echoes 1 MiB and then serves HTTP on port 80 (hostfwd from the host port "http") to curl and fetches from the host's web server (port "web").  The UDP echo prober runs
# alongside through a hostfwd rule (port "echo").
requires_tests=(test_tcp_host_peer test_net_udp_echo)
ports=(tcp:ctrl tcp:web tcp:http udp:echo)
qemu_args() {
  printf '%s\n' -netdev "user,id=n0,hostfwd=udp:127.0.0.1:${PORT[echo]}-:7,hostfwd=tcp:127.0.0.1:${PORT[http]}-:80" \
    -device virtio-net-pci,netdev=n0
}
helper() { python3 tools/tcp_peer.py http --ctrl "${PORT[ctrl]}" --web "${PORT[web]}" --http "${PORT[http]}" --udp "${PORT[echo]}"; }
check() {
  helper_wait && cat "$HLOG" &&
    grep -q '^tcp_peer: http ok' "$HLOG" && grep -q '^udp_echo_probe: ok' "$HLOG"
}
