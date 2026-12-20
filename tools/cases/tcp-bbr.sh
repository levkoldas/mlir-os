# The TCP bulk test (tools/tcp_peer.py bulk: 1 GiB guest -> host, 64 MiB
# back; UDP echo through a hostfwd rule) with BBR (net/cc_bbr.mlir) as the
# system's congestion controller, chosen by the boot argument net.cc=bbr
# (net/cc.mlir cc_default).  The guest reports the controller of the bulk
# connection from tcp_info ("tcp: bulk controller bbr").
# exclusive=1: runs alone on the host (tools/verify.sh), the BBR pacing and
# bandwidth measurement being timing-sensitive.
exclusive=1
timeout=300
requires_tests=(test_tcp_host_peer test_net_udp_echo)
ports=(tcp:ctrl tcp:sink udp:echo)
boot_args=(net.cc=bbr)
qemu_args() {
  printf '%s\n' -netdev "user,id=n0,hostfwd=udp:127.0.0.1:${PORT[echo]}-:7" \
    -device virtio-net-pci,netdev=n0
}
helper() { tcp_bulk_peer --udp "${PORT[echo]}"; }
check() {
  helper_wait && cat "$HLOG" &&
    grep -q '^tcp_peer: bulk ok' "$HLOG" && grep -q '^udp_echo_probe: ok' "$HLOG" &&
    grep -aq '^tcp: bulk controller bbr' "$LOG"
}
