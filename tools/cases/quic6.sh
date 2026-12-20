# HTTP/3 over IPv6 (guest/test/net/quic/h3_host_test.mlir
# test_quic6_h3_host): in the network namespace of tools/netns_tcp.sh the
# relay (tools/tap_relay.py ra) advertises fd00:2::/64 so the guest
# autoconfigures an RFC 7217 address; the guest connects to the host's
# control port on fd00:2::2 and tools/quic_peer.py drives curl
# --http3-only straight to the guest's address, UDP 443, while
# tools/udp_echo_probe.py probes the UDP echo service over IPv6.
netns=1
requires_tests=(test_quic6_h3_host test_net_udp_echo)
ports=(udp:relay udp:qemu tcp:ctrl)
qemu_args() {
  printf '%s\n' -device virtio-rng-pci -device virtio-net-pci,netdev=n0 \
    -netdev "socket,id=n0,udp=127.0.0.1:${PORT[relay]},localaddr=127.0.0.1:${PORT[qemu]}"
}
helper() {
  python3 tools/tap_relay.py ra tap0 "${PORT[relay]}" "${PORT[qemu]}" > "$W/relay.log" 2>&1 &
  echo $! > "$W/relay.pid"
  wait_ready "$W/relay.log" 30 $! || return 1
  python3 tools/quic_peer.py --family 6 --bind fd00:2::2 --udp-host 'ff02::1%tap0' \
    7 "${PORT[ctrl]}" 443
}
check() {
  helper_wait
  local st=$? relay start=$SECONDS
  relay=$(<"$W/relay.pid")
  kill -TERM "$relay"
  while kill -0 "$relay" 2>/dev/null && (( SECONDS - start < 10 )); do sleep 0.05; done
  cat "$HLOG" "$W/relay.log"
  (( st == 0 )) && grep -q '^quic_peer: ok' "$HLOG" && grep -q '^udp_echo_probe: ok' "$HLOG" &&
    grep -q '^tap_relay: ra ok' "$W/relay.log"
}
