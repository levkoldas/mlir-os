# The vhost-net datapath (SPEC 27.2): virtio-net on a host TAP device
# with vhost=on, so the guest's frames move between the virtqueues and
# tap0 in the kernel's vhost worker instead of QEMU's userspace loop.  The
# case runs in a private user + network namespace (tools/netns_tcp.sh:
# tap0 = 10.0.2.2, MAC 52:55:0a:00:02:02) that holds QEMU, dnsmasq (DHCP
# only: the single lease 10.0.2.15/24, router 10.0.2.2, DNS server
# 10.0.2.3 as QEMU's user network announces it, which test_net_dhcp checks;
# no DNS test runs in this case) and the namespace's own Linux TCP stack;
# tools/tcp_peer.py bulk on 10.0.2.2 runs the same
# exchange as the tcp-bulk case (1 MiB echo, 1 GiB guest -> host, 64 MiB
# back, SHA-256 both ways) and probes the guest's UDP echo service at
# 10.0.2.15 directly.  Skipped, with the missing device or permission,
# when /dev/net/tun or /dev/vhost-net is not read-write or no TAP can be
# created in an unprivileged namespace (tools/lib.sh tap_unusable).
netns=1
timeout=300
requires_tests=(test_tcp_host_peer test_net_udp_echo)
ports=(tcp:ctrl tcp:sink)
requires_host() { ! tap_unusable; }
qemu_args() {
  printf '%s\n' -device virtio-rng-pci
  tap_net tap0
}
# dnsmasq runs in its debug mode (--no-daemon): in the foreground, as the
# namespace's root without switching user or group (setgroups is denied in
# an unprivileged user namespace), logging to dnsmasq.log (its stderr copy
# goes to dnsmasq.out).
helper() {
  dnsmasq --no-daemon --user=root --conf-file=/dev/null --port=0 \
    --interface=tap0 --bind-interfaces --dhcp-range=10.0.2.15,10.0.2.15,255.255.255.0,1h \
    --dhcp-option=option:dns-server,10.0.2.3 \
    --dhcp-leasefile="$W/dnsmasq.leases" --log-facility="$W/dnsmasq.log" --log-dhcp \
    > "$W/dnsmasq.out" 2>&1 &
  local dns=$! start=$SECONDS st
  until grep -q 'sockets bound exclusively to interface tap0' "$W/dnsmasq.log" 2>/dev/null; do
    if ! kill -0 "$dns" 2>/dev/null || (( SECONDS - start >= 10 )); then
      echo "net-tap: dnsmasq did not start"
      cat "$W/dnsmasq.log" 2>/dev/null
      kill "$dns" 2>/dev/null
      return 1
    fi
    sleep 0.05
  done
  TCP_PEER_BIND=10.0.2.2 tcp_bulk_peer --udp-host 10.0.2.15 --udp 7
  st=$?
  kill "$dns"
  wait "$dns"
  return $st
}
check() {
  helper_wait
  local st=$?
  cat "$HLOG"
  (( st == 0 )) && grep -q '^tcp_peer: bulk ok' "$HLOG" && grep -q '^udp_echo_probe: ok' "$HLOG" &&
    grep -q 'DHCPACK(tap0) 10.0.2.15' "$W/dnsmasq.log"
}
