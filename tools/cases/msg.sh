# Private message transport against the host Noise peer: QEMU's user
# network, hostfwd "msg" -> the guest's msg port 19000 (tools/noise_peer.py,
# IK initiator, reading the guest's static key from the serial log; 100
# messages of 1 byte to 64 KiB, single- and multi-fragment, echoed, then a
# replayed and a tampered packet that must not be delivered) and "echo" ->
# the UDP echo service (tools/udp_echo_probe.py).
requires_tests=(test_msg_host_peer test_net_udp_echo)
ports=(udp:msg udp:echo)
qemu_args() {
  printf '%s\n' -netdev "user,id=n0,hostfwd=udp:127.0.0.1:${PORT[msg]}-:19000,hostfwd=udp:127.0.0.1:${PORT[echo]}-:7" \
    -device virtio-net-pci,netdev=n0
}
helper() {
  python3 tools/udp_echo_probe.py 127.0.0.1 "${PORT[echo]}" &
  "$PY" tools/noise_peer.py peer "$LOG" 127.0.0.1 "${PORT[msg]}" --profile basic
  local st=$?
  wait
  return $st
}
check() {
  helper_wait && cat "$HLOG" &&
    grep -q '^noise_peer: ok' "$HLOG" && grep -q '^udp_echo_probe: ok' "$HLOG"
}
