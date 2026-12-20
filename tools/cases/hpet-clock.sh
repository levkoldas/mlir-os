# TSC frequency without kvmclock or CPUID leaf 0x16 (the maximum basic
# leaf capped at 0x15): core/clock.mlir must calibrate against the HPET
# from the ACPI HPET table, log that source, and the whole suite must pass
# on the resulting TSC clock; test_clock_hpet checks monotonic_ns against
# the HPET over 200 ms.
# exclusive=1: runs alone on the host (tools/verify.sh), the TSC
# calibration against the HPET and the suite's timing tests on that clock
# being timing-sensitive.
suite=full
exclusive=1
requires_tests=(test_clock_hpet)
case_env() { printf '%s\n' CPU=host,-kvmclock,level=0x15; }
qemu_args() { printf '%s\n' -device virtio-rng-pci; }
check() {
  grep -aqE '^clock: tsc_hz=[0-9]+ hpet$' "$LOG" || {
    echo "missing 'clock: tsc_hz=<hz> hpet'"
    return 1
  }
}
