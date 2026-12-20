#!/usr/bin/env bash
# Network namespace of the verify cases with netns=1 (tcp-oob, tcp-reorder,
# tcp-ecn, tcp6, quic6, mcast, net-tap):
# run by tools/verify.sh as `unshare -rn tools/netns_tcp.sh CMD...`.
#
# Inside the new namespace it brings lo up and creates tap0 = 10.0.2.2/24
# and fd00:2::2/64 (no DAD; the link-local address is the kernel's EUI-64
# one) with MAC 52:55:0a:00:02:02, accepting no router advertisements
# (tools/tap_relay.py ra plays the router towards the guest only), then
# runs CMD: the case's helpers
# (tools/tap_relay.py connecting tap0 to the guest's socket netdev, or
# QEMU's own tap netdev on tap0 with vhost-net in net-tap;
# tools/tcp_peer.py bound to 10.0.2.2) and QEMU all live in it, so the
# guest reaches the namespace's own Linux TCP stack.
set -euo pipefail
ip link set lo up
ip tuntap add dev tap0 mode tap
ip link set dev tap0 address 52:55:0a:00:02:02
echo 0 > /proc/sys/net/ipv6/conf/tap0/accept_ra
ip addr add 10.0.2.2/24 dev tap0
ip -6 addr add fd00:2::2/64 dev tap0 nodad
ip link set dev tap0 up
exec "$@"
