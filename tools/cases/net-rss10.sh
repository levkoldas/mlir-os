# net-rss with 10 queue pairs on 10 vCPUs: the same vhost-user device,
# required tests and checks, so pair-indexed state beyond the first 8
# pairs (the coalescing tuners, device removal) is exercised;
# test_netcoal_device reads back the explicit coalescing setting of every
# pair.
requires_tests=(test_netdrv_rss_device test_netdrv_mq_steering test_netdrv_offload_tcp test_net_dhcp test_netcoal_device)
case_env() { printf '%s\n' CPUS=10; }
qemu_args() {
  vhost_mem
  printf '%s\n' -chardev "socket,id=vn,path=$W/net.sock" \
    -device vhost-user-test-device-pci,chardev=vn,virtio-id=1,num_vqs=21,config_size=24,vq_size=256
}
helper() {
  start_vhost "$W/net.sock" python3 tools/vhost/net_backend.py "$W/net.sock" --frontend device --pairs 10 --no-mrg --expect-tso
}
check() {
  helper_wait; cat "$HLOG"
  grep -q '^net_backend: ok' "$HLOG" && grep -q '^net_backend: icmp echo ok' "$HLOG" &&
    grep -q '^net_backend: udp echo ok' "$HLOG" && grep -aq '^netdrv: mq ok pairs 10' "$LOG" &&
    grep -q '^net_backend: notf_coal vq_set vq 18 usecs 1000000 packets 64' "$HLOG" &&
    grep -q '^net_backend: notf_coal vq_get vq [0-9]* usecs 1000000 packets 64' "$HLOG" &&
    grep -q '^net_backend: coal burst 64 frames' "$HLOG" &&
    grep -aq '^netcoal: burst irqs off [0-9]* on [0-9]*' "$LOG"
}
