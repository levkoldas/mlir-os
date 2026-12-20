# vhost-vsock with a fresh guest CID and SEQPACKET (seqpacket=on requires
# the host's vhost-vsock to offer VIRTIO_VSOCK_F_SEQPACKET);
# tools/vsock_e2e.py on the host echoes 1 MiB with the guest, provokes a
# reset on a closed port, pings the guest's listener and exchanges
# SEQPACKET messages with the guest's echo (boundaries, MSG_EOR,
# truncation), then serves the guest shell's `vsock listen` / `vsock
# listen -s` / `vsock connect` (test_vsock_shell); the digest it sent must
# be the one the guest printed.  test_vsock_rebind (after the echo, so the
# SEQPACKET and shell exchanges run on the new binding) unbinds the device
# with a listener open and binds it again.  The helper's listener on
# "multi" echoes the 16 connections test_vsock_parallel opens (8 one after
# another, then 8 at once from different CPUs; 32 KiB each).
requires_tests=(test_vsock_echo test_vsock_seqpacket test_vsock_shell test_vsock_rebind test_vsock_parallel)
ports=(cid:cid vsock:echo vsock:listen vsock:closed vsock:seq vsock:multi)
qemu_args() { printf '%s\n' -device "vhost-vsock-pci,guest-cid=${PORT[cid]},seqpacket=on"; }
helper() { python3 tools/vsock_e2e.py "${PORT[cid]}" "${PORT[echo]}" "${PORT[listen]}" "${PORT[closed]}" "${PORT[seq]}" "${PORT[multi]}"; }
check() {
  helper_wait || return 1
  local sha
  sha=$(sed -n 's/^vsock_e2e: ok sha256 \([0-9a-f]*\)$/\1/p' "$HLOG")
  [[ -n $sha ]] && grep -aq "^vsock: echo bytes 1048576 sha256 $sha" "$LOG" &&
    grep -q '^vsock_e2e: seqpacket ok messages 7$' "$HLOG" &&
    grep -q '^vsock_e2e: shell ok$' "$HLOG" &&
    grep -aq '^vsock: seqpacket messages 7 eor 1 trunc 1$' "$LOG" &&
    (( $(grep -c '^vsock_e2e: multi echoed 32768 bytes$' "$HLOG") == 16 ))
}
