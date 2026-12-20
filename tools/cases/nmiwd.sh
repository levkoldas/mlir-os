# A kernel in which no task can run: test_nmiwd_stall (guest/test/core/
# nmiwd_test.mlir) wedges every CPU with interrupts disabled, so neither a
# task nor a timer callback (nor the runner's per-test watchdog task) runs
# again.  The NMI watchdog (core/nmiwd.mlir: HPET timer, NMI to CPU 0)
# must panic once the heartbeat is more than 20 s old: the report names
# the watchdog, shows the frame CPU 0 was spinning in (symbolized: the
# wedge loop or the test calling it) and ends with its end marker, at which
# QEMU is stopped.
timeout=180
qemu_args() { printf '%s\n' -device virtio-rng-pci; }
run() {
  local args
  mapfile -t args < <(qemu_args)
  boot --kill-at '^---\[ end panic \]---$' 1 "$LOG" "$timeout" "$IMAGE" "${args[@]}"
}
check() {
  local f=0 l
  grep -aq '^nmiwd: not started' "$LOG" && { grep -a '^nmiwd:' "$LOG"; f=1; }
  for l in '^PANIC watchdog: no task ran for \(ms\) [0-9a-f]{16} rip=[0-9a-f]{16} err=' \
    '^ cr0=[0-9a-f]{16} cr2=[0-9a-f]{16} cr3=[0-9a-f]{16} cr4=' \
    '^Call trace:$' \
    '^  #0 [0-9a-f]{16} (nmiwd_wedge|test_nmiwd_stall)\+0x[0-9a-f]+$' \
    '^---\[ end panic \]---$'; do
    grep -aqE "$l" "$LOG" || { echo "missing /$l/"; f=1; }
  done
  # Reported after 20 s without a heartbeat, at one of the next NMIs (1 s apart; a loaded host delays them).
  local ms
  ms=$(grep -aoE '^PANIC watchdog: no task ran for \(ms\) [0-9a-f]{16}' "$LOG" | awk '{print $NF}')
  if [[ -n $ms ]]; then
    ms=$((16#$ms))
    (( ms > 20000 && ms < 30000 )) || { echo "stall reported after $ms ms"; f=1; }
  fi
  return $f
}
