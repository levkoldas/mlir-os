# The guest against the Linux TCP stack of a private network namespace
# (tap0 = 10.0.2.2 set up by tools/netns_tcp.sh) behind tools/tap_relay.py
# on a socket netdev; tools/tcp_peer.py listens on 10.0.2.2.
# tcp-oob: urgent data both ways against BSD sockets (MSG_OOB, SIOCATMARK,
# SO_OOBINLINE).
netns=1
requires_tests=(test_tcp_host_peer)
ports=(udp:relay udp:qemu tcp:ctrl)
qemu_args() {
  printf '%s\n' -device virtio-rng-pci -device virtio-net-pci,netdev=n0 \
    -netdev "socket,id=n0,udp=127.0.0.1:${PORT[relay]},localaddr=127.0.0.1:${PORT[qemu]}"
}
helper() {
  python3 tools/tap_relay.py none tap0 "${PORT[relay]}" "${PORT[qemu]}" > "$W/relay.log" 2>&1 &
  echo $! > "$W/relay.pid"
  wait_ready "$W/relay.log" 30 $! || return 1
  TCP_PEER_BIND=10.0.2.2 python3 tools/tcp_peer.py oob --ctrl "${PORT[ctrl]}"
}
# The relay prints its verdict when SIGTERM ends it.
check() {
  helper_wait
  local st=$? relay start=$SECONDS
  relay=$(<"$W/relay.pid")
  kill -TERM "$relay"
  while kill -0 "$relay" 2>/dev/null && (( SECONDS - start < 10 )); do sleep 0.05; done
  cat "$HLOG" "$W/relay.log"
  (( st == 0 )) && grep -q '^tcp_peer: oob ok' "$HLOG" && grep -q '^tap_relay: none ok' "$W/relay.log"
}
