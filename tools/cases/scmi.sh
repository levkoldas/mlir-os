# SCMI (Base, Power domain, System power, Sensor, Performance, Clock,
# Reset, Voltage, Power capping and Pin control protocols, notifications on
# the eventq) implemented by tools/vhost/scmi_backend.py on the generic
# vhost-user-test-device-pci, in two boots.
#
# Boot 1 (test image): the back-end's log must show the discovery pages
# (sensor descriptors, clock rates, performance levels, a function's pins,
# a pin's settings), the notifications it delivered (power state, both trip
# point directions, none for a falling crossing of the rising-only trip
# point; cpu_clk following the cpu level and none for the agent's own
# uart_clk rate; level and limits changes from the agent and from the
# platform's power cap; a reset; the platform lowering the cpu cap under
# the soc cap; a measurement out of its band), the system power requests
# the tests made, every error status the tests provoke, no dropped
# notification and a token sequence that advanced by one per command and
# wrapped.
#
# Boot 2 (production image, machine resets allowed, a second back-end):
# once the guest subscribed to SYSTEM_POWER_STATE_NOTIFIER the case asks
# the back-end (its SYSREQ file) for a graceful reboot; the guest's power
# task runs `reboot`, which asks the platform for a forceful cold reset
# (logged by the back-end, which cannot reset QEMU) and then resets
# through ACPI.  After the second subscription a graceful shutdown follows
# the same way through `poweroff` (SCMI, then ACPI S5): QEMU must exit with
# status 0.
#
# The boots share nothing (own back-end, socket, logs) and run at once
# (boots=2: tools/verify.sh reserves two VMs for the case).
boots=2
requires_tests=(test_scmi_base test_scmi_power test_scmi_sensor test_scmi_shell
  test_scmi_clock test_scmi_perf test_scmi_reset test_scmi_voltage test_scmi_powercap
  test_scmi_system test_scmi_pinctrl test_scmi_sys_request)
logs=("$LOG" "$OUT/scmi-power.log")
PHLOG=$OUT/scmi-power.helper
scmi_dev() {
  vhost_mem
  printf '%s\n' -chardev "socket,id=vscmi,path=$1" \
    -device vhost-user-test-device-pci,chardev=vscmi,virtio-id=32,num_vqs=2
}
qemu_args() { scmi_dev "$W/scmi.sock"; }
helper() { start_vhost "$W/scmi.sock" python3 tools/vhost/scmi_backend.py "$W/scmi.sock"; }
# sysreq N WORD: once boot 2's log shows the Nth subscription, asks the
# back-end for a graceful WORD (written aside, then renamed into place).
sysreq() {
  local n=0
  until (( n >= $1 )); do
    sleep 0.1
    n=$(grep -ac 'scmi: system power notifications on' "${logs[1]}" 2>/dev/null)
  done
  echo "$2" > "$W/sysreq.tmp" && mv "$W/sysreq.tmp" "$W/sysreq"
}
run() {
  [[ -f $PROD_IMAGE ]] || { echo "missing $PROD_IMAGE; run build/build.sh image" >> "$LOG"; return 1; }
  local args st1 st2 b1 h2 drv
  mapfile -t args < <(qemu_args)
  boot "$LOG" "$timeout" "$IMAGE" "${args[@]}" &
  b1=$!
  start_vhost "$W/scmi2.sock" python3 tools/vhost/scmi_backend.py "$W/scmi2.sock" "$W/sysreq" \
    > "$PHLOG" 2>&1 &
  h2=$!
  if ! wait_ready "$PHLOG" 30 "$h2"; then
    kill_tree "$h2"
    kill_tree "$b1"
    wait "$b1"
    return 1
  fi
  { sysreq 1 reboot && sysreq 2 shutdown; } &
  drv=$!
  mapfile -t args < <(scmi_dev "$W/scmi2.sock")
  REBOOT_OK=1 boot --exit "${logs[1]}" "$timeout" "$PROD_IMAGE" "${args[@]}"
  st2=$?
  kill_tree "$drv"
  wait "$drv" 2>/dev/null
  wait "$h2"
  wait "$b1"
  st1=$?
  (( st1 == 0 && st2 == 0 ))
}
check() {
  helper_wait
  local s l
  for s in base power sensor clock perf reset voltage powercap system pinctrl; do
    grep -aq "^scmi: $s ok" "$LOG" || { echo "no scmi: $s ok"; return 1; }
  done
  grep -aq '^scmi: ready, base protocol version 0000000000020001, protocols 9' "$LOG" || return 1
  while IFS= read -r l; do
    grep -q "^scmi_backend: $l" "$HLOG" || { echo "missing: $l"; return 1; }
  done <<'LINES'
SENSOR_DESCRIPTION_GET index=0 returned=4 remaining=2
SENSOR_DESCRIPTION_GET index=4 returned=2 remaining=0
CLOCK_DESCRIBE_RATES clock=2 index=0 returned=14 remaining=6
CLOCK_DESCRIBE_RATES clock=2 index=14 returned=6 remaining=0
CLOCK_DESCRIBE_RATES clock=1 segment
PERFORMANCE_DESCRIBE_LEVELS domain=1 index=0 returned=5 remaining=3
PERFORMANCE_DESCRIBE_LEVELS domain=1 index=5 returned=3 remaining=0
VOLTAGE_DESCRIBE_LEVELS domain=1 segment
PINCTRL_LIST_ASSOCIATIONS function=2 index=0 returned=3 remaining=2
PINCTRL_LIST_ASSOCIATIONS function=2 index=3 returned=2 remaining=0
PINCTRL_SETTINGS_GET pin=0 skip=0 returned=6 remaining=2
PINCTRL_SETTINGS_GET pin=0 skip=6 returned=2 remaining=0
PINCTRL_SETTINGS_CONFIGURE group=1 function=0x1 configs=0
PINCTRL_SETTINGS_CONFIGURE pin=2 configs=2 4:10000 10:8000
SYSTEM_POWER_STATE_SET agent=1 state=warm_reset forceful
SYSTEM_POWER_STATE_SET agent=1 state=shutdown graceful
system power notifications on
notify POWER_STATE_CHANGED domain=0 state=0x40000000
notify SENSOR_TRIP_POINT_EVENT sensor=0 tp=0 dir=up
notify SENSOR_TRIP_POINT_EVENT sensor=0 tp=0 dir=down
notify SENSOR_TRIP_POINT_EVENT sensor=0 tp=1 dir=up
notify CLOCK_RATE_CHANGED agent=0 clock=0 rate=1600000000
notify PERFORMANCE_LEVEL_CHANGED agent=1 domain=0 level=200
notify PERFORMANCE_LIMITS_CHANGED agent=1 domain=0 max=300 min=200
notify PERFORMANCE_LIMITS_CHANGED agent=0 domain=0 max=200 min=100
notify RESET_ISSUED agent=1 domain=0 state=0x0
powercap domain 1 cap 4000 -> 3000 (platform: parent cap 3000)
notify POWERCAP_CAP_CHANGED agent=0 domain=1 cap=3000 pai=10000
notify POWERCAP_MEASUREMENTS_CHANGED domain=1 power=300
LINES
  ! grep -q 'tp=1 dir=down' "$HLOG" && ! grep -q 'CLOCK_RATE_CHANGED .* clock=1 ' "$HLOG" || return 1
  for s in NOT_SUPPORTED INVALID_PARAMETERS DENIED NOT_FOUND OUT_OF_RANGE PROTOCOL_ERROR IN_USE; do
    grep -q "^scmi_backend: cmd .* status=$s " "$HLOG" || { echo "no status $s"; return 1; }
  done
  grep -E '^scmi_backend: summary .* dropped=0 tokens=sequential wraps=[1-9]' "$HLOG" || return 1
  # Boot 2: each graceful request reached the power task, which went
  # through SCMI first and then ACPI, in this order.
  local want got
  want='notify SYSTEM_POWER_STATE_NOTIFIER agent=0 graceful state=cold_reset timeout=0
SYSTEM_POWER_STATE_SET agent=1 state=cold_reset forceful
notify SYSTEM_POWER_STATE_NOTIFIER agent=0 graceful state=shutdown timeout=10000
SYSTEM_POWER_STATE_SET agent=1 state=shutdown forceful'
  got=$(grep -aE '^scmi_backend: (notify SYSTEM_POWER_STATE_NOTIFIER|SYSTEM_POWER_STATE_SET) ' "$PHLOG" |
    sed 's/^scmi_backend: //')
  [[ $got == "$want" ]] || { echo "power back-end: $got"; return 1; }
  want='scmi: platform requests graceful reboot (agent 0, timeout 0 ms)
reboot: via scmi
reboot: via acpi
scmi: platform requests graceful shutdown (agent 0, timeout 10000 ms)
poweroff: via scmi'
  # (A request can land after the shell's prompt, on its line.)
  got=$(grep -aoE '(scmi: platform requests|reboot: via|poweroff: via).*' "${logs[1]}")
  [[ $got == "$want" ]] || { echo "power guest: $got"; return 1; }
  grep -aE '^scmi_backend: summary .* dropped=0 ' "$PHLOG"
}
