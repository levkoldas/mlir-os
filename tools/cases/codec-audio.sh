# Audio encoders end to end: test_audenc_host (guest/test/media/codec/
# audenc_test.mlir) encodes integer-generated signals as FLAC (levels 0, 5,
# 8), G.711 mu-law / A-law WAV and IMA ADPCM WAV, checks its own decodes
# and prints every stream; tools/audenc_check.py verifies them with the
# host flac (`flac -t`, bit-exact `flac -d`) and ffmpeg (decode equal to
# the guest's, SNR), and the G.711 / ADPCM bytes against the reference
# quantisers.
requires_tests=(test_audenc_host test_flac_decode test_flac_decode_errors test_flacenc_levels)
qemu_args() { :; }
check() { python3 tools/audenc_check.py "$LOG"; }
