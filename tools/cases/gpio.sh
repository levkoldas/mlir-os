# virtio-gpio served by tools/vhost/gpio_backend.py: 32 lines, outputs 0-7
# wired to inputs 8-15, a host pulse train on line 16.  Checks what the
# device saw the guest do, the INVALID return of line 10's buffer around
# IRQ_TYPE NONE (returned by the disable, or refused on arrival when the
# eventq worker sees it after the requestq worker disabled the line: the
# rings run on threads of their own; both are INVALID to the driver), and
# the host's 8 pulses each reported VALID.
requires_tests=(test_gpio_device test_gpio_shell)
qemu_args() {
  vhost_mem
  printf '%s\n' -chardev "socket,id=vgpio,path=$W/gpio.sock" -device vhost-user-gpio-pci,chardev=vgpio
}
helper() { start_vhost "$W/gpio.sock" python3 tools/vhost/gpio_backend.py "$W/gpio.sock"; }
check() {
  helper_wait && cat "$HLOG" &&
    grep -aq '^gpio: loopback irqs and host pulses ok' "$LOG" && grep -q '^gpio_backend: ok$' "$HLOG" &&
    grep -q '^gpio_backend: get_line_names$' "$HLOG" &&
    grep -q '^gpio_backend: set_value 0 1$' "$HLOG" &&
    grep -q '^gpio_backend: set_direction 0 out$' "$HLOG" &&
    grep -q '^gpio_backend: set_direction 8 in$' "$HLOG" &&
    grep -q '^gpio_backend: irq 8 valid$' "$HLOG" &&
    grep -Eq '^gpio_backend: irq 10 invalid( \(not enabled or already unmasked\))?$' "$HLOG" &&
    grep -q '^gpio_backend: line 16 pulses 8 valid 8$' "$HLOG"
}
