# QEMU's virtio-net on a vhost-user back-end (tools/vhost/net_backend.py:
# link peer like slirp_responder plus a TCP endpoint and the steering
# reflector) with 4 queue pairs, one MSI-X vector per queue, checksum/TSO
# offloads both ways and merged receive buffers.  The back-end exits when
# QEMU disconnects and prints its verdict.
requires_tests=(test_netdrv_mq_steering test_netdrv_offload_tcp test_net_dhcp)
qemu_args() {
  vhost_mem
  printf '%s\n' -chardev "socket,id=vn,path=$W/net.sock" \
    -netdev vhost-user,id=n0,chardev=vn,queues=4 \
    -device virtio-net-pci,netdev=n0,mq=on,vectors=10
}
helper() {
  start_vhost "$W/net.sock" python3 tools/vhost/net_backend.py "$W/net.sock" --frontend netdev --pairs 4 --expect-tso
}
check() {
  helper_wait; cat "$HLOG"
  grep -q '^net_backend: ok' "$HLOG" && grep -q '^net_backend: icmp echo ok' "$HLOG" &&
    grep -q '^net_backend: udp echo ok' "$HLOG" && grep -aq '^netdrv: mq ok' "$LOG"
}
