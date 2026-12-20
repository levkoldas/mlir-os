# The panic's console flush (io/serial.mlir, Panic): test_serial_panic of
# guest/test/io/serial_test.mlir prints the stress lines of
# test_serial_stress from every CPU, three held lines while it claims the
# console and a partial line, and panics while the UART is still far
# behind; the boot is killed once the report is on the serial line.
# tools/serial_stress_check.py --panic checks every stress line arrived
# intact, once and in order; the held lines, then the partial line, each
# on a line of its own, must come after the stress lines' done line and
# before the PANIC line, and the report must be whole.
timeout=300
run() {
  BOOT_APPEND="case=serial-panic only=test_serial_panic" boot --kill-at '^---\[ end panic \]---$' 1 \
    "$LOG" "$timeout" "$IMAGE"
}
check() {
  python3 tools/serial_stress_check.py --panic "$LOG" || return 1
  awk '
    /^sstress done workers / { d = NR }
    $0 == "serial: panic held 0" { h0 = NR }
    $0 == "serial: panic held 1" { h1 = NR }
    $0 == "serial: panic held 2" { h2 = NR }
    $0 == "serial: panic partial" { p = NR }
    /^PANIC serial: panic test 000000000000002a / { k = NR }
    /^---\[ end panic \]---$/ { e = NR }
    END {
      if (!(d && h0 && h1 && h2 && p && k && e && d < h0 && h0 < h1 && h1 < h2 && h2 < p && p < k && k < e)) {
        printf "serial-panic: order done %d held %d %d %d partial %d panic %d end %d\n", d, h0, h1, h2, p, k, e
        exit 1
      }
    }' "$LOG"
}
