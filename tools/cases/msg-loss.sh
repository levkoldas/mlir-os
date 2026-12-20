# Private message transport under loss: tools/noise_peer.py (QEMU user
# network, hostfwd "msg" -> the guest's msg port 19000) drops 10% of the
# datagrams in both directions (handshake included; random.Random seed 7,
# so a run is reproducible) while it exchanges multi-fragment messages of
# up to 300 KiB with the guest's echo service (test_msg_loss_peer).  Every
# echo must come back intact; the guest test requires its own
# retransmission counter (msg_stat 9) to be nonzero and prints it.  "echo"
# -> the UDP echo service (tools/udp_echo_probe.py, without loss), which
# every networked case serves.
requires_tests=(test_msg_loss_peer test_net_udp_echo)
ports=(udp:msg udp:echo)
timeout=240
qemu_args() {
  printf '%s\n' -netdev "user,id=n0,hostfwd=udp:127.0.0.1:${PORT[msg]}-:19000,hostfwd=udp:127.0.0.1:${PORT[echo]}-:7" \
    -device virtio-net-pci,netdev=n0
}
helper() {
  python3 tools/udp_echo_probe.py 127.0.0.1 "${PORT[echo]}" &
  "$PY" tools/noise_peer.py peer "$LOG" 127.0.0.1 "${PORT[msg]}" --profile loss --loss 0.1 --seed 7 --seconds 220
  local st=$?
  wait
  return $st
}
check() {
  helper_wait && cat "$HLOG" && grep -q '^noise_peer: ok' "$HLOG" &&
    grep -q '^udp_echo_probe: ok' "$HLOG" &&
    grep -aq '^msg: fragments sent [0-9]* retransmitted [1-9]' "$LOG"
}
