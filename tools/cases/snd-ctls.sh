# virtio-sound control elements (VIRTIO_SND_F_CTLS): QEMU's
# vhost-user-snd-pci with controls=on served by tools/vhost/snd_backend.py
# (two PCM streams played and recorded in real time, five control
# elements, CTL_NOTIFY events).  test_snd_ctls drives every control
# request and the shell's `snd ctl`; the device tests of snd_test.mlir
# (PCM info, playback pacing, capture, paced writer statistics) run
# against the same back-end.  The back-end's log must show CTLS
# negotiated, the CTL_INFO cache filled and one control re-queried after
# its INFO notify, every refused request the test provokes, the notifies
# it sent with none left queued, and periods played and recorded.
# (ENUM_ITEMS of a non-enumerated control never reaches the device: the
# driver refuses it from the cached CTL_INFO type, -EINVAL in the test.)
requires_tests=(test_snd_ctls test_snd_pcm_info test_snd_playback test_snd_capture test_snd_play_free)
qemu_args() {
  vhost_mem
  printf '%s\n' -chardev "socket,id=vsnd,path=$W/snd.sock" \
    -device vhost-user-snd-pci,chardev=vsnd,controls=on
}
helper() { start_vhost "$W/snd.sock" python3 tools/vhost/snd_backend.py "$W/snd.sock"; }
check() {
  helper_wait
  local s
  for s in 'features ctls=1' 'ctl INFO id=0 count=5 status=OK' 'ctl INFO id=0 count=1 status=OK' \
    'ctl ENUM_ITEMS id=2 items=3 status=OK' \
    'ctl READ id=0 value=80,80 status=OK' 'ctl WRITE id=0 value=50,60 status=OK' \
    'ctl WRITE id=0 value=101,0 status=BAD_MSG' 'ctl WRITE id=4 value=0 status=BAD_MSG' \
    'ctl TLV_READ id=0 len=16 status=OK' 'ctl TLV_WRITE id=3 words=1,8,4294965796,20 status=OK' \
    'ctl TLV_COMMAND id=3 words=16,4,7 status=OK' 'ctl TLV_COMMAND id=0 words=16,4,7 status=BAD_MSG' \
    'ctl WRITE id=2 value=1 status=OK' 'notify id=2 mask=VALUE' 'notify id=0 mask=VALUE|INFO' \
    'ctl READ id=0 value=63,40 status=OK' 'ctl WRITE id=1 value=0 status=OK' \
    'ctl WRITE id=3 value=-500 status=OK' 'notify id=3 mask=TLV' 'notify id=0 mask=INFO' \
    'pcm START stream=0 status=OK' 'pcm RELEASE stream=1 status=OK'; do
    grep -q "^snd_backend: $s\$" "$HLOG" || { echo "no '$s'"; return 1; }
  done
  grep -Eq '^snd_backend: summary ctl_requests=[0-9]+ notifies=[0-9]+ pending_events=0 tx_periods=[1-9][0-9]* rx_periods=[1-9][0-9]*$' "$HLOG"
}
