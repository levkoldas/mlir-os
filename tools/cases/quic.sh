# HTTP/3 (guest/test/net/quic/h3_host_test.mlir): the guest serves UDP 443
# through a hostfwd rule from the host port "h3" (control TCP "ctrl", UDP
# echo hostfwd "echo");
# tools/quic_peer.py drives curl --http3-only.  test_quic_shards
# (guest/test/net/quic/shard_test.mlir) must run here: 12 concurrent
# connections over the endpoint's worker shards.
requires_tests=(test_quic_h3_host test_net_udp_echo test_quic_shards)
ports=(tcp:ctrl udp:h3 udp:echo)
qemu_args() {
  printf '%s\n' -netdev "user,id=n0,hostfwd=udp:127.0.0.1:${PORT[echo]}-:7,hostfwd=udp:127.0.0.1:${PORT[h3]}-:443" \
    -device virtio-net-pci,netdev=n0
}
helper() { python3 tools/quic_peer.py "${PORT[echo]}" "${PORT[ctrl]}" "${PORT[h3]}"; }
check() {
  helper_wait && cat "$HLOG" &&
    grep -q '^quic_peer: ok' "$HLOG" && grep -q '^udp_echo_probe: ok' "$HLOG"
}
