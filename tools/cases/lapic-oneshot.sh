# Local APIC timer without TSC-deadline mode (CPUID.1:ECX[24] cleared):
# core/lapic.mlir must fall back to one-shot mode, log its measured count
# rate, and the timer and scheduler tests must pass on it.
# exclusive=1: runs alone on the host (tools/verify.sh), its timer lateness
# and scheduler fairness checks being timing-sensitive.
suite=full
exclusive=1
requires_tests=(test_timer_order test_timer_lateness test_wheel_fire test_sched_irq_time test_sched_fairness)
case_env() { printf '%s\n' CPU=host,-tsc-deadline; }
qemu_args() { printf '%s\n' -device virtio-rng-pci; }
check() {
  grep -aqE '^lapic: timer one-shot [0-9]+$' "$LOG" || {
    echo "missing 'lapic: timer one-shot <counts/s>'"
    return 1
  }
}
