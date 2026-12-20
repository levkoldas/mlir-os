# Image encoders checked on the host: test_imgenc_host
# (guest/test/media/codec/imgenc_host_test.mlir) prints every encoder's
# output for synthetic images as IMGENC records and tools/imgenc_check.py
# decodes them with Pillow (lossless formats bit-exact against the printed
# source digest, JPEG and quantised GIF within PSNR bounds, chroma
# sampling, restart markers, animation frames, delays and loop).  No
# device beyond base's.
requires_tests=(test_imgenc_host)
qemu_args() { printf '%s\n' -device virtio-rng-pci; }
check() { python3 tools/imgenc_check.py "$LOG"; }
