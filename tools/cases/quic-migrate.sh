# QUIC transport through tools/quic_relay.py on a socket netdev (ports
# "relay"/"qemu"): the relay plays the user network (DHCP 10.0.2.15, gateway,
# DNS, probes) and reflects UDP sent to 10.0.3.2 back to the guest, so the
# guest's QUIC client (to 10.0.3.2:4433) and server (port 4433) talk
# through it (guest/test/net/quic/conn_test.mlir, scenario 7).
# quic-ecn: CE on every 5th ECT datagram; quic-migrate: the client's port
# is rebound after 300 datagrams (NAT rebinding) and the client later
# migrates to a new port itself.  QEMU dumps the frames (filter-dump) for
# tools/pcap_quic.py.
requires_tests=(test_quic_relay_migrate)
ports=(udp:relay udp:qemu)
qemu_args() {
  socket_net "${PORT[relay]}" "${PORT[qemu]}"
  printf '%s\n' -object "filter-dump,id=f0,netdev=n0,file=$W/frames.pcap"
}
# exec: check() signals the relay itself through helper_pid.
helper() { exec python3 tools/quic_relay.py "${PORT[relay]}" "${PORT[qemu]}" --server-port 4433 --rebind-after 300 --stats "$W/relay.json"; }
# The relay writes its statistics on SIGTERM.
check() {
  kill -TERM "$helper_pid"; helper_wait; cat "$HLOG"
  grep -aq '^quic: scenario 7 ' "$LOG" &&
    python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); r=s["rebind"]; print("quic-migrate relay: rebind", r, "client ports", s["client_ports"]); sys.exit(not (r and len(s["client_ports"]) >= 2))' "$W/relay.json" &&
    python3 tools/pcap_quic.py "$W/frames.pcap" --server-port 4433 --dcid-len 8 --expect 'client-ports>=2' --expect 'client-ports-seen>=3'
}
