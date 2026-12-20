# HTTP/3 client and server against aioquic (guest/test/net/quic/
# h3_client_host_test.mlir, tools/h3_peer.py in the build/out/venv venv):
# control TCP "ctrl", the host's aioquic server on UDP "server", hostfwd
# udp "client" -> the guest's 443 for the aioquic client, hostfwd udp
# "echo" -> the UDP echo service.  Beyond the peer's verdict: the guest's
# second request ran on its pooled connection ("h3: reused 1" on the
# console), an HTTP Datagram went both ways on an open request and every
# pooled connection sent GOAWAY when the guest closed its pool; the
# loopback tests test_h3_goaway (server GOAWAY failover) and
# test_quic_datagram (QUIC DATAGRAM frames) must have run with the network.
requires_tests=(test_h3_client_host test_h3_goaway test_quic_datagram test_net_udp_echo)
ports=(tcp:ctrl udp:server udp:client udp:echo)
qemu_args() {
  printf '%s\n' -netdev "user,id=n0,hostfwd=udp:127.0.0.1:${PORT[echo]}-:7,hostfwd=udp:127.0.0.1:${PORT[client]}-:443" \
    -device virtio-net-pci,netdev=n0
}
helper() { "$PY" tools/h3_peer.py "${PORT[echo]}" "${PORT[ctrl]}" "${PORT[server]}" "${PORT[client]}"; }
check() {
  helper_wait && cat "$HLOG" &&
    grep -q '^h3_peer: ok' "$HLOG" && grep -q '^udp_echo_probe: ok' "$HLOG" &&
    grep -q '^h3_peer: datagram ok' "$HLOG" && grep -q '^h3_peer: goaway ok' "$HLOG" &&
    grep -aq '^h3: reused 1' "$LOG"
}
