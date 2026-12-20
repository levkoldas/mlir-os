# virtio-sound recording into a WAV file checked by tools/wav_check.py.
requires_tests=(test_snd_capture test_snd_playback)
qemu_args() {
  printf '%s\n' -audiodev "wav,id=snd0,path=$W/snd.wav" -device virtio-sound-pci,audiodev=snd0
}
check() { python3 tools/wav_check.py --mode tone "$W/snd.wav"; }
