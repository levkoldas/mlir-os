# HTTP/3 (guest/test/net/quic/h3_host_test.mlir, tools/quic_peer.py with
# curl --http3-only, including a 1 MiB response) with BBR
# (net/cc_bbr.mlir) as the congestion controller of the guest's QUIC
# connections, chosen by the boot argument net.cc=bbr (net/cc.mlir
# cc_default).  The guest reports how many connections started with it
# during the session ("quic: congestion controller bbr, N connections").
# exclusive=1: runs alone on the host (tools/verify.sh), the BBR pacing and
# bandwidth measurement being timing-sensitive.
exclusive=1
requires_tests=(test_quic_h3_host test_net_udp_echo)
ports=(tcp:ctrl udp:h3 udp:echo)
boot_args=(net.cc=bbr)
qemu_args() {
  printf '%s\n' -netdev "user,id=n0,hostfwd=udp:127.0.0.1:${PORT[echo]}-:7,hostfwd=udp:127.0.0.1:${PORT[h3]}-:443" \
    -device virtio-net-pci,netdev=n0
}
helper() { python3 tools/quic_peer.py "${PORT[echo]}" "${PORT[ctrl]}" "${PORT[h3]}"; }
check() {
  helper_wait && cat "$HLOG" &&
    grep -q '^quic_peer: ok' "$HLOG" && grep -q '^udp_echo_probe: ok' "$HLOG" &&
    grep -aq '^quic: congestion controller bbr, [1-9][0-9]* connections' "$LOG"
}
