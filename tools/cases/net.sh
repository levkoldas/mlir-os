# Socket netdev with tools/slirp_responder.py playing QEMU's user network
# (ARP, DHCP, ICMP echo, DNS, SNTP) and probing the guest (ICMP echo, UDP
# echo); rss=on offers VIRTIO_NET_F_RSS (software RSS in QEMU).
requires_tests=(test_net_dhcp test_net_ping test_net_dns test_net_sntp test_net_udp_echo)
ports=(udp:relay udp:qemu)
qemu_args() { socket_net "${PORT[relay]}" "${PORT[qemu]}"; }
helper() { python3 tools/slirp_responder.py "${PORT[relay]}" "${PORT[qemu]}"; }
check() {
  grep -q '^slirp_responder: icmp echo ok' "$HLOG" && grep -q '^slirp_responder: udp echo ok' "$HLOG"
}
