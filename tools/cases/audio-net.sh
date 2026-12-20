# Network audio (`play --net`, media/netsrc.mlir) on QEMU's user network:
# test_play_net checks the negotiated device formats, prints
# "audio-net: listening" and runs `play --net 5004`; tools/audio_stream.py
# then sends 8 s of a 440 Hz RTP L16/48000/2 stream through the hostfwd
# rule "rtp" -> the guest's UDP 5004 with 0..3 ms jitter, 3% of packets
# held back behind their successor and a +300 ppm sender clock.  The
# guest plays it into a WAV audiodev; check() requires the helper to have
# sent everything, the play statistics line, and tools/wav_check.py --mode
# net: the 440 Hz tone for at least 5 s and no silence over 50 ms after
# startup.  As in every networked case, tools/udp_echo_probe.py exercises
# the guest's UDP echo service through hostfwd "echo".
requires_tests=(test_play_net test_net_udp_echo)
ports=(udp:rtp udp:echo)
qemu_args() {
  printf '%s\n' -netdev "user,id=n0,hostfwd=udp:127.0.0.1:${PORT[rtp]}-:5004,hostfwd=udp:127.0.0.1:${PORT[echo]}-:7" \
    -device virtio-net-pci,netdev=n0 \
    -audiodev "wav,id=snd0,path=$W/net.wav" -device virtio-sound-pci,audiodev=snd0
}
helper() {
  python3 tools/udp_echo_probe.py 127.0.0.1 "${PORT[echo]}" &
  python3 tools/audio_stream.py --log "$LOG" --port "${PORT[rtp]}" \
    --seconds 8 --ppm 300 --jitter-ms 3 --reorder 0.03
  local st=$?
  wait
  return $st
}
check() {
  helper_wait && cat "$HLOG" && grep -q '^audio_stream: sent 1600 packets' "$HLOG" &&
    grep -q '^udp_echo_probe: ok' "$HLOG" || return 1
  grep -a '^play: ' "$LOG"
  grep -aqE '^play: net packets [0-9]+, lost [0-9]+, late [0-9]+, duplicate 0, reordered [1-9][0-9]*, overflow 0, bad 0,.* sender clock \+[0-9]+ ppm$' "$LOG" &&
    python3 tools/wav_check.py --mode net "$W/net.wav"
}
