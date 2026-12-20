# HTTPS with the persistent TLS identity (net/tls/identity.mlir: an ECDSA
# P-256 and an ML-DSA-65 certificate) under QEMU's user network,
# tools/tcp_peer.py on the host (see guest/test/net/tcp_host_test.mlir).
# Three boots, each with its own peer: the guest connects to the control
# port, echoes 1 MiB, serves HTTPS on port 443 (hostfwd from the host port
# "https") once its identity is available (object store on a disk,
# virtio-rtc wall clock, DHCP address), prints it with `net cert`; the
# peer, trusting both PEMs, fetches https://10.0.2.15/ with curl (OpenSSL
# lists mldsa65 first: the guest must sign with ML-DSA-65) and with
# openssl s_client -sigalgs mldsa65 and -sigalgs ecdsa_secp256r1_sha256,
# and the guest fetches its own page over HTTPS with http_get (its client
# also prefers mldsa65).  The UDP echo prober runs alongside.
#   boot 1, blank disk A: a new identity is generated and stored
#   boot 2, disk A again: the same identity (equal SHA-256 of both
#           certificates)
#   boot 3, blank disk B: another identity (both SHA-256 differ)
# Boots 1 and 2 share disk A, so they run in order; boot 3 runs alongside
# them (boots=2) with a port set of its own (ctrl2, https2, echo2: QEMU's
# hostfwd and the peer bind host ports), passed to its guest under the
# usual names.
requires_tests=(test_tcp_host_peer test_net_udp_echo test_ip6_secret_stored)
ports=(tcp:ctrl tcp:https udp:echo tcp:ctrl2 tcp:https2 udp:echo2)
logs=("$OUT/https-1.log" "$OUT/https-2.log" "$OUT/https-3.log")
boots=2
# QEMU arguments of a boot with disk $1 and port set $2 ("" or 2).
https_args() {
  printf '%s\n' -netdev "user,id=n0,hostfwd=udp:127.0.0.1:${PORT[echo$2]}-:7,hostfwd=tcp:127.0.0.1:${PORT[https$2]}-:443" \
    -device virtio-net-pci,netdev=n0 -device virtio-rng-pci -device virtio-rtc-pci \
    -device virtio-blk-pci,drive=d0
  disk_drive "$1" d0
}
# One boot on disk $1 with serial log $2 and port set $3; prints the
# SHA-256 of the identity's ECDSA and ML-DSA-65 certificates
# ("<ecdsa>:<mldsa>").  The peer's output is $2.peer.
https_boot() {
  local args peer w words=() set=$3
  mapfile -t args < <(https_args "$1" "$set")
  # The guest finds its ports as ctrl, https and echo.
  read -ra words <<< "$BOOT_APPEND"
  for w in "${!words[@]}"; do
    [[ ${words[w]} == ports=* ]] &&
      words[w]="ports=ctrl=${PORT[ctrl$set]},https=${PORT[https$set]},echo=${PORT[echo$set]}"
  done
  python3 tools/tcp_peer.py https --ctrl "${PORT[ctrl$set]}" --https "${PORT[https$set]}" \
    --udp "${PORT[echo$set]}" --serial "$2" > "$2.peer" 2>&1 &
  peer=$!
  wait_ready "$2.peer" 30 "$peer" || { kill_tree "$peer"; return 1; }
  BOOT_APPEND="${words[*]}" boot "$2" "$timeout" "$IMAGE" "${args[@]}" || { kill_tree "$peer"; return 1; }
  wait "$peer"; local st=$?
  (( st == 0 )) && grep -q '^tcp_peer: https ok' "$2.peer" && grep -q '^udp_echo_probe: ok' "$2.peer" || return 1
  local ec ml
  ec=$(sed -n 's/^tcp_peer: identity sha256 \([0-9a-f]*\)$/\1/p' "$2.peer" | tail -1)
  ml=$(sed -n 's/^tcp_peer: identity mldsa65 sha256 \([0-9a-f]*\)$/\1/p' "$2.peer" | tail -1)
  [[ -n $ec && -n $ml ]] && echo "$ec:$ml"
}
run() {
  local a1 a2 b pa pb sa sb l
  truncate -s 64M "$W/a.img" "$W/b.img"
  rm -f "$W/ids-a" "$W/ids-b" "${logs[0]}.peer" "${logs[1]}.peer" "${logs[2]}.peer"
  (
    a1=$(https_boot "$W/a.img" "${logs[0]}" "") && [[ -n $a1 ]] || exit 1
    a2=$(https_boot "$W/a.img" "${logs[1]}" "") && [[ -n $a2 ]] || exit 1
    echo "$a1 $a2" > "$W/ids-a"
  ) &
  pa=$!
  ( b=$(https_boot "$W/b.img" "${logs[2]}" 2) && [[ -n $b ]] && echo "$b" > "$W/ids-b" ) &
  pb=$!
  wait "$pa"; sa=$?
  wait "$pb"; sb=$?
  for l in "${logs[@]}"; do [[ -f $l.peer ]] && cat "$l.peer" >> "$HLOG"; done
  (( sa == 0 && sb == 0 )) || return 1
  read -r a1 a2 < "$W/ids-a"
  b=$(<"$W/ids-b")
  echo "identity disk A boot 1 $a1, boot 2 $a2, disk B $b" >> "$HLOG"
  [[ $a1 == "$a2" && ${a1%:*} != "${b%:*}" && ${a1#*:} != "${b#*:}" ]]
}
