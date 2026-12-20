# TCP over IPv6 against the Linux stack of a private network namespace
# (tap0 = fd00:2::2/64, tools/netns_tcp.sh) behind tools/tap_relay.py ra on
# a socket netdev: the relay sends router advertisements for fd00:2::/64
# (L, A, R) on tap0's behalf, so the guest autoconfigures an RFC 7217
# address, joins its solicited-node groups with MLDv2 reports (the relay
# requires them) and learns the host's global address; tools/tcp_peer.py
# listens on fd00:2::2 and runs the echo exchange
# (guest/test/net/tcp_host_test.mlir test_tcp6_host_peer) while
# tools/udp_echo_probe.py probes the guest's UDP echo service over IPv6
# through the all-nodes group.
netns=1
requires_tests=(test_tcp6_host_peer test_net_udp_echo)
ports=(udp:relay udp:qemu tcp:ctrl)
qemu_args() {
  printf '%s\n' -device virtio-rng-pci -device virtio-net-pci,netdev=n0 \
    -netdev "socket,id=n0,udp=127.0.0.1:${PORT[relay]},localaddr=127.0.0.1:${PORT[qemu]}"
}
helper() {
  python3 tools/tap_relay.py ra tap0 "${PORT[relay]}" "${PORT[qemu]}" > "$W/relay.log" 2>&1 &
  echo $! > "$W/relay.pid"
  wait_ready "$W/relay.log" 30 $! || return 1
  TCP_PEER_BIND=fd00:2::2 python3 tools/tcp_peer.py echo --ctrl "${PORT[ctrl]}" \
    --family 6 --udp-host 'ff02::1%tap0' --udp 7
}
# The relay prints its verdict when SIGTERM ends it.
check() {
  helper_wait
  local st=$? relay start=$SECONDS
  relay=$(<"$W/relay.pid")
  kill -TERM "$relay"
  while kill -0 "$relay" 2>/dev/null && (( SECONDS - start < 10 )); do sleep 0.05; done
  cat "$HLOG" "$W/relay.log"
  (( st == 0 )) && grep -q '^tcp_peer: echo ok' "$HLOG" && grep -q '^udp_echo_probe: ok' "$HLOG" &&
    grep -q '^tap_relay: ra ok' "$W/relay.log"
}
