# QUIC transport through tools/quic_relay.py on a socket netdev (ports
# "relay"/"qemu"): the relay plays the user network (DHCP 10.0.2.15, gateway,
# DNS, probes) and reflects UDP sent to 10.0.3.2 back to the guest, so the
# guest's QUIC client (to 10.0.3.2:4433) and server (port 4433) talk
# through it (guest/test/net/quic/conn_test.mlir, scenario 6).
# quic-ecn: CE on every 5th ECT datagram; quic-migrate: the client's port
# is rebound after 300 datagrams (NAT rebinding) and the client later
# migrates to a new port itself.  QEMU dumps the frames (filter-dump) for
# tools/pcap_quic.py.
requires_tests=(test_quic_relay_ecn)
ports=(udp:relay udp:qemu)
qemu_args() {
  socket_net "${PORT[relay]}" "${PORT[qemu]}"
  printf '%s\n' -object "filter-dump,id=f0,netdev=n0,file=$W/frames.pcap"
}
# exec: check() signals the relay itself through helper_pid.
helper() { exec python3 tools/quic_relay.py "${PORT[relay]}" "${PORT[qemu]}" --server-port 4433 --ce-every 5 --stats "$W/relay.json"; }
# The relay writes its statistics on SIGTERM.
check() {
  kill -TERM "$helper_pid"; helper_wait; cat "$HLOG"
  grep -aq '^quic: scenario 6 ' "$LOG" &&
    python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); e=s["ecn_from_guest"]; t=sum(d["ect0"] for d in e.values()); m=sum(s["ce_marked"].values()); print("quic-ecn relay: ect0 from guest", t, "ce marked", m); sys.exit(not (t > 0 and m > 0))' "$W/relay.json" &&
    python3 tools/pcap_quic.py "$W/frames.pcap" --server-port 4433 --expect 'ect0-from-guest>=10' --expect 'ce-to-guest>=1'
}
