# QEMU's user-mode network (slirp): DHCP, then DNS and SNTP against
# tools/netpeer.py serve on the host (ports "dns" (UDP and TCP), "ntp",
# "dot" (DNS over TLS) and "he" (the Happy Eyeballs target), reached as the
# gateway 10.0.2.2; the guest's tests configure them from its command
# line), and tools/udp_echo_probe.py reaching the guest's UDP echo service
# through a hostfwd rule.  Nothing leaves the machine.  The user backend
# has one queue pair; mq=on still offers VIRTIO_NET_F_MQ
# (max_virtqueue_pairs 1).  The check requires the TCP fallback query
# (RFC 7766) and four DNS-over-TLS queries over a single TLS connection,
# two of them pipelined in one write (RFC 7858 §3.4 reuse, RFC 7766
# §6.2.1.1; the strict-profile attempt never completes a
# handshake), and the DNS 0x20 fallback: nocase.test, answered with the
# question in lower case, asked again in lower case (test_net_dns_nocase;
# the first query's random case is lower case only by chance).
requires_tests=(test_net_dhcp test_net_ping test_net_dns test_net_sntp test_net_udp_echo
  test_net_dns_edns test_net_dns_tcp test_net_dns_tls test_net_connect_he test_net_dns_nocase)
ports=(udp:echo both:dns udp:ntp tcp:dot tcp:he)
qemu_args() {
  printf '%s\n' -netdev "user,id=n0,hostfwd=udp:127.0.0.1:${PORT[echo]}-:7" \
    -device virtio-net-pci,netdev=n0,mq=on,vectors=10
}
helper() {
  python3 tools/netpeer.py serve --dns "${PORT[dns]}" --ntp "${PORT[ntp]}" \
    --dot "${PORT[dot]}" --he "${PORT[he]}" > "$W/servers.log" 2>&1 &
  wait_ready "$W/servers.log" 30 $! || return 1
  python3 tools/udp_echo_probe.py 127.0.0.1 "${PORT[echo]}"
}
check() {
  helper_wait && grep -q '^udp_echo_probe: ok' "$HLOG" || return 1
  cat "$W/servers.log"
  grep -q '^dns tcp queries 1$' "$W/servers.log" &&
    grep -q '^dns dot queries 4$' "$W/servers.log" &&
    grep -q '^dns dot batch 2$' "$W/servers.log" &&
    [[ $(grep -c '^dns dot handshake ok' "$W/servers.log") == 1 ]] &&
    grep -qx 'dns nocase.test: question nocase.test' "$W/servers.log"
}
