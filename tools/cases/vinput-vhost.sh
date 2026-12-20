# Relative pointer and vhost-user input: QEMU's virtio-mouse-pci (serial
# RING0RELPTR) driven by tools/qmp_rel.py through QMP input-send-event rel
# and btn events once the guest prints "VINPUT REL READY", and
# vhost-user-input-pci served by tools/vhost/input_backend.py (serial
# RING0VHOSTI: configuration through the back-end, scripted eventq packets
# after an LED_SCROLLL report, statusq LED reports logged).  QEMU gives
# relative events to the first input handler registered for them, so the
# i8042 PS/2 mouse is turned off.  The back-end's log must show every
# configuration selection the driver reads, the LED reports, the script
# fully delivered; tools/qmp_rel.py must have sent its packets.
requires_tests=(test_vinputio_relptr test_vinputio_vhost)
case_env() { printf '%s\n' MACHINE=q35,accel=kvm,i8042=off; }
qemu_args() {
  vhost_mem
  printf '%s\n' -device virtio-mouse-pci,serial=RING0RELPTR \
    -chardev "socket,id=vin,path=$W/input.sock" -device vhost-user-input-pci,chardev=vin \
    -qmp "unix:$W/qmp.sock,server=on,wait=off"
}
helper() {
  python3 tools/qmp_rel.py "$W/qmp.sock" "$LOG" &
  local q=$! s
  start_vhost "$W/input.sock" python3 tools/vhost/input_backend.py "$W/input.sock"
  s=$?
  wait "$q" && return "$s"
}
check() {
  helper_wait || return 1
  local s
  for s in 'ID_NAME subsel=0 size=22' 'ID_SERIAL subsel=0 size=11' 'ID_DEVIDS subsel=0 size=8' \
    'PROP_BITS subsel=0 size=1' 'EV_BITS subsel=1 size=35' 'EV_BITS subsel=2 size=2' \
    'EV_BITS subsel=3 size=1' 'EV_BITS subsel=17 size=1' 'ABS_INFO subsel=0 size=20' \
    'ABS_INFO subsel=1 size=20'; do
    grep -q "^input_backend: config select=$s\$" "$HLOG" || { echo "no config $s"; return 1; }
  done
  grep -q '^input_backend: statusq type=EV_LED code=0 value=1$' "$HLOG" &&
    grep -q '^input_backend: statusq type=EV_LED code=2 value=1$' "$HLOG" &&
    grep -q '^input_backend: statusq type=EV_SYN code=0 value=0$' "$HLOG" &&
    grep -q '^input_backend: script queued events=17$' "$HLOG" &&
    grep -Eq '^input_backend: summary configs=[0-9]+ status=[0-9]+ led_reports=[0-9]+ delivered=17 pending=0$' "$HLOG" &&
    grep -q '^qmp_rel: sent 10 packets$' "$HLOG"
}
