# The TCP bulk test (1 GiB guest -> host, 64 MiB back) with virtio-net
# behind VT-d (tools/tcp_peer.py bulk; UDP echo through a hostfwd rule),
# booted with iommu.strict=1: every unmap invalidates the IOTLB before it
# returns (io/dma.mlir strict mode instead of the deferred flush queues).
timeout=300
requires_tests=(test_tcp_host_peer test_net_udp_echo)
ports=(tcp:ctrl tcp:sink udp:echo)
boot_args=(iommu.strict=1)
case_env() { printf '%s\n' MACHINE=q35,accel=kvm,kernel-irqchip=split; }
qemu_args() {
  printf '%s\n' -device intel-iommu,intremap=on \
    -netdev "user,id=n0,hostfwd=udp:127.0.0.1:${PORT[echo]}-:7" \
    -device virtio-net-pci,netdev=n0,iommu_platform=on,disable-legacy=on
}
helper() { tcp_bulk_peer --udp "${PORT[echo]}"; }
check() {
  helper_wait && cat "$HLOG" &&
    grep -q '^tcp_peer: bulk ok' "$HLOG" && grep -q '^udp_echo_probe: ok' "$HLOG" &&
    grep -q '^dma: [0-9a-f]* strict$' "$LOG"
}
