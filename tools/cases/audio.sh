# The audio graph tests play through the deadline player into a WAV file;
# tools/wav_check.py --mode mix finds the 1 kHz + 440 Hz mix in it.
requires_tests=(test_audio_mix_play)
qemu_args() {
  printf '%s\n' -audiodev "wav,id=snd0,path=$W/audio.wav" -device virtio-sound-pci,audiodev=snd0
}
check() { python3 tools/wav_check.py --mode mix "$W/audio.wav"; }
