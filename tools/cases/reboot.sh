# Machine reset (guest/acpi/acpi.mlir q35_reboot through the shell's
# `reboot`): QEMU runs without -no-reboot (REBOOT_OK), and
# test_reboot_cycle keeps a boot counter in CMOS NVRAM.  Boot 1 resets
# through the FADT reset register, boot 2 through a forced CF9 write, boot 3
# passes; the log must show three boots and exactly those two resets, each
# after the shell printed the FADT register.
requires_tests=(test_reboot_cycle)
# Three boots of the test image.
timeout=900
case_env() { printf '%s\n' REBOOT_OK=1; }
qemu_args() { :; }
check() {
  local boots vias regs
  boots=$(grep -ac '^RING0: long mode ok' "$LOG")
  vias=$(grep -a '^reboot: via ' "$LOG" | tr '\n' ' ')
  regs=$(grep -ac '^reboot: reset register space 1 address 0xcf9 value 0xf$' "$LOG")
  echo "boots=$boots vias='$vias' regs=$regs"
  [[ $boots == 3 && $vias == 'reboot: via acpi reboot: via cf9 ' && $regs == 2 ]]
}
