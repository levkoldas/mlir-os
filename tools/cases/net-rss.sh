# The generic vhost-user device with tools/vhost/net_backend.py as the whole
# virtio-net device: RSS, hash reports, GUEST_TSO into 64 KiB "big"
# buffers (no MRG_RXBUF), notification coalescing (VQ_NOTF_COAL /
# NOTF_COAL): the back-end logs every setting and really holds used-buffer
# notifications, test_netcoal_device sees at most 2 receive interrupts for
# a 64-frame burst held by {1 s, 64 packets}.
requires_tests=(test_netdrv_rss_device test_net_dhcp test_netcoal_device)
qemu_args() {
  vhost_mem
  printf '%s\n' -chardev "socket,id=vn,path=$W/net.sock" \
    -device vhost-user-test-device-pci,chardev=vn,virtio-id=1,num_vqs=9,config_size=24,vq_size=256
}
helper() {
  start_vhost "$W/net.sock" python3 tools/vhost/net_backend.py "$W/net.sock" --frontend device --pairs 4 --no-mrg --expect-tso
}
check() {
  helper_wait; cat "$HLOG"
  grep -q '^net_backend: ok' "$HLOG" && grep -q '^net_backend: icmp echo ok' "$HLOG" &&
    grep -q '^net_backend: udp echo ok' "$HLOG" && grep -aq '^netdrv: mq ok' "$LOG" &&
    grep -q '^net_backend: notf_coal tx_set usecs 8 packets 64' "$HLOG" &&
    grep -q '^net_backend: notf_coal vq_set vq [0-9]* usecs 0 packets 0' "$HLOG" &&
    grep -q '^net_backend: notf_coal vq_set vq [0-9]* usecs 1000000 packets 64' "$HLOG" &&
    grep -q '^net_backend: notf_coal vq_get vq [0-9]* usecs 1000000 packets 64' "$HLOG" &&
    grep -q '^net_backend: coal burst 64 frames' "$HLOG" &&
    grep -aq '^netcoal: burst irqs off [0-9]* on [0-9]*' "$LOG"
}
