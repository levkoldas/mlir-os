# Every virtio device model QEMU offers without a back-end of ours
# (device_list in tools/lib.sh); tools/vserial_echo.py is the host end of
# the virtio-serial data port.
requires_tests=(test_cons_console_port test_cons_data_port test_balloon_stats test_rtcio_device
  test_gpu_status test_vinputio_devices test_snd_pcm_info test_nsm_shell test_nsm_attest_extend)
qemu_args() { device_list; }
helper() { python3 tools/vserial_echo.py "$W/vserial.sock" "$W/vserial.txt"; }
# QEMU has exited: the serial helper sees EOF and finishes its file.
check() {
  helper_wait &&
    [[ $(<"$W/vconsole.txt") == "RING0 virtio-console ok" ]] &&
    [[ $(<"$W/vserial.txt") == "ECHO RING0 HOST INPUT" ]]
}
