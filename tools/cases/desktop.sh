# The desktop hub and window manager (guest/desktop/desktop.mlir, wm.mlir)
# on virtio-gpu with a virtio keyboard and tablet: the tests of
# guest/test/desktop/desktop_test.mlir open, reflow, close, float,
# fullscreen and move windows across workspaces with the real compositor,
# feed keys and pointer events through the UI layer (bindings, grab,
# regions, focus, Super + drag), test_desktop_content attaches an image
# layer as a window's content layer (desk_window_content),
# test_desktop_float_ranks moves a floating window across workspaces and
# checks the floating windows' stacking, and test_desktop_input asks
# tools/desktop_input.py to type key chords and click with the tablet over
# QMP ("DESKTOP KEYS ...", "DESKTOP CLICK ..."), then holds its settled
# two-window frame ("desktop: presented ..." then "desktop: held"), which
# the helper's QMP screendump must match.  test_launcher_input and
# test_viewer_window (guest/test/desktop/launcherui_test.mlir) open the
# launcher with Super + Space, type a query, hold its frame ("launcher:
# held"), run an action with Enter and close with Escape, then open the
# JPEG fixture in a viewer window and hold that frame ("viewer: held").
# The lock screen (guest/test/desktop/lock_test.mlir, desktop/lock.mlir):
# test_lock_screen walks its states with in-guest key events (greeter,
# grab and desktop lock, no / wrong / right password, editing keys, the
# minute timer only while shown, no frames while idle), test_lock_input
# asks the helper for Super+L, typed passwords ("DESKTOP TYPE word") and
# Return over QMP and holds the locked greeter and the wrong-password
# greeter ("lock: presented ..." then "lock: held") for screendumps.  The
# password lives in the desktop settings, so the case has a store disk;
# desktop.time= freezes the greeter's clock and date (UTC: a tz= would
# break test_tz_boot_default, which every case runs).
# System monitor (desktop/monitor.mlir): test_monitor_input asks for Super
# + M ("DESKTOP KEYS super_m"), holds the settled window fed by a fixed
# data source ("monitor: presented ...", "monitor: held") for the same
# screendump check, then drives its card focus, visibility and close.
# Shell window (desktop/shellwin.mlir): test_shellwin_input asks for Super
# + Return, types "echo hello | wc" and Return ("DESKTOP TYPE ...",
# "DESKTOP KEYS ret"), holds the settled window with its block
# ("shellwin: presented ...", "shellwin: held") for the same screendump
# check, then interrupts "sleep 10" with Ctrl-C and recalls it with Up;
# test_shellwin_session opens and closes windows racing their line's end,
# and presses Return during a line ("DESKTOP KEYS ret") before a passwd
# run with keypad Enter ("DESKTOP KEYS kp_enter") that must still ask.
# test_ui_chrome (guest/test/desktop/chrome_test.mlir; after the hub's
# tests in table order) starts the chrome (bar, dock, notification cards,
# OSD): the bar's frame with the wall clock frozen (desktop.time=) is
# reported "chrome" and held ("DESKTOP HOLD chrome") for the screendump
# check; a click on workspace pip 3 switches to it; a click on the bottom
# edge reveals the dock, a tablet jump off the edge to the display's
# centre ("DESKTOP MOVE") hides it, the edge reveals it again and a click
# on its test app's tile launches it; an
# EV_NOTICE (what the shell's `notify` posts) shows a card that a click
# dismisses; the volume-up key raises the volume by 5 and shows the OSD,
# which fades after its hold.
requires_tests=(test_desktop_windows test_desktop_bindings test_desktop_content test_desktop_pointer test_desktop_float_ranks test_desktop_input
  test_launcher_input test_viewer_window test_lock_screen test_lock_input test_monitor_input test_shellwin_input test_shellwin_session
  test_ui_chrome)
boot_args=(desktop.time=1798761600)
qemu_args() {
  printf '%s\n' -device virtio-rng-pci
  store_disk 1
  printf '%s\n' -device virtio-keyboard-pci,serial=RING0VINPUT \
    -device virtio-tablet-pci,serial=RING0TABLET \
    -vga none -device virtio-gpu-pci,id=gpu0 \
    -qmp "unix:$W/qmp.sock,server=on,wait=off"
}
helper() { python3 tools/desktop_input.py "$W/qmp.sock" "$LOG" "$W/screen.ppm"; }
timeout=420
check() { helper_wait; local st=$?; cat "$HLOG"; return $st; }
