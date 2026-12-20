# The storage case's disks and the net case's network at once.
suite=full
requires_tests=(test_blk_rw test_net_dhcp test_net_udp_echo)
ports=(udp:relay udp:qemu)
qemu_args() { blk_disks 1; socket_net "${PORT[relay]}" "${PORT[qemu]}"; }
helper() { python3 tools/slirp_responder.py "${PORT[relay]}" "${PORT[qemu]}"; }
check() {
  grep -q '^slirp_responder: icmp echo ok' "$HLOG" && grep -q '^slirp_responder: udp echo ok' "$HLOG"
}
