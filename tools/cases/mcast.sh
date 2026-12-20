# Multicast membership and ICMP errors against a private network namespace
# (tap0 = 10.0.2.2 / fd00:2::2, tools/netns_tcp.sh) behind
# tools/tap_relay.py mcast on a socket netdev: the relay plays the router
# (RAs, so the guest autoconfigures IPv6) and an IGMPv3 / MLDv2 querier,
# checks the guest's reports for 239.1.2.3 and ff15::1:2 (join, answer to
# its General Query, leave) and sends datagrams to both groups (and to a
# group the guest did not join); the guest
# (guest/test/net/mcast_test.mlir test_mcast_host) must receive them
# through its receive filter (the virtio-net MAC table) and gets
# -ECONNREFUSED on connected UDP sockets from Linux's ICMP / ICMPv6 Port
# Unreachable for the port "refuse".  tools/udp_echo_probe.py probes the
# guest's UDP echo service over IPv6 through the all-nodes group.
netns=1
requires_tests=(test_mcast_host test_net_udp_echo)
ports=(udp:relay udp:qemu udp:mc udp:refuse)
qemu_args() {
  printf '%s\n' -device virtio-rng-pci -device virtio-net-pci,netdev=n0 \
    -netdev "socket,id=n0,udp=127.0.0.1:${PORT[relay]},localaddr=127.0.0.1:${PORT[qemu]}"
}
helper() {
  python3 tools/tap_relay.py mcast tap0 "${PORT[relay]}" "${PORT[qemu]}" "${PORT[mc]}" \
    "${PORT[refuse]}" > "$W/relay.log" 2>&1 &
  local relay=$!
  echo $relay > "$W/relay.pid"
  wait_ready "$W/relay.log" 30 $relay || return 1
  python3 tools/udp_echo_probe.py --family 6 'ff02::1%tap0' 7
}
# The relay prints its verdict when SIGTERM ends it.
check() {
  helper_wait
  local st=$? relay start=$SECONDS
  relay=$(<"$W/relay.pid")
  kill -TERM "$relay"
  while kill -0 "$relay" 2>/dev/null && (( SECONDS - start < 10 )); do sleep 0.05; done
  cat "$HLOG" "$W/relay.log"
  (( st == 0 )) && grep -q '^udp_echo_probe: ok' "$HLOG" && grep -q '^tap_relay: mcast ok' "$W/relay.log"
}
