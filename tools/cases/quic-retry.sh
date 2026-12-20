# Retry and 0-RTT of the guest's HTTP/3 server against curl --http3-only
# (guest/test/net/quic/h3_cases_test.mlir, tools/quic_cases.py retry):
# control TCP "ctrl", hostfwd udp "h3" -> 443, UDP echo hostfwd "echo" -> 7;
# the frames go to a pcap for tools/pcap_quic.py.
requires_tests=(test_quic_host_cases test_net_udp_echo)
ports=(tcp:ctrl udp:h3 udp:echo)
qemu_args() {
  printf '%s\n' -netdev "user,id=n0,hostfwd=udp:127.0.0.1:${PORT[echo]}-:7,hostfwd=udp:127.0.0.1:${PORT[h3]}-:443" \
    -device virtio-net-pci,netdev=n0 -object "filter-dump,id=f0,netdev=n0,file=$W/frames.pcap"
}
helper() { "$PY" tools/quic_cases.py retry "${PORT[ctrl]}" "${PORT[h3]}" --echo-port "${PORT[echo]}"; }
check() {
  helper_wait && cat "$HLOG" && grep -q '^quic_cases: ok retry' "$HLOG" &&
    python3 tools/pcap_quic.py "$W/frames.pcap" --expect 'retry-from-guest>=2' --expect 'initial-to-guest>=4'
}
