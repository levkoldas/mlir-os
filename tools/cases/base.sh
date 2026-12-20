# Every test without a device beyond virtio-rng (the transport's queue
# reset, consumer cancel and threaded polling on its queue, the halt-poll
# MSR, the data-parallel library kernels of guest/test/lib and their
# benches); tools/frame_verify.py
# decodes the Zstandard frames the compression tests print, and
# the console lines of test_serial_irq_putc (a 300-byte task line and two
# timer-callback lines written while it was buffered) must each appear
# intact on a line of their own; tools/serial_stress_check.py checks that
# every line of test_serial_stress (workers migrating between CPUs and a
# timer callback printing at once) arrived intact, once and in order;
# tools/symbolize.py folds the stack samples test_trace_sample copied to
# the console into a profile in which the sampled spinner appears; the
# lines test_serial_claim printed while it claimed the console appear
# session line first, then the held log lines in order, none lost.  The
# BLAKE2b and Argon2id known answers, the Argon2id parallel-versus-serial
# fill and its bench (guest/test/crypto/argon2_test.mlir) must pass.
# shard=1: tools/verify.sh splits the run over concurrent boots
# (shard=i/K, guest/test/runner.mlir); LOG is their concatenation.
suite=full
shard=1
requires_tests=(test_mm_stress test_kstack_slots test_work_continuation_library test_phys_deferred test_zero_bulk test_mesh_parallel test_tlsf_remote test_slab_nodes test_rng_dev_read test_serial_irq_putc test_irq_shell test_cmd_dev_absent test_serial_stress
  test_gif_anim_ooo_bench test_tls_chain_cv_fork_bench test_png_decode_bench test_gif_wu_bench test_mesh_compact_bench test_noise_ik_fork
  test_virtio_qreset_timeout test_virtio_cancel_rng test_virtio_poll_yield test_haltpoll_msr
  test_acpi_reset_reg test_nsm_codec test_trace_sample test_serial_claim
  test_irq_vector_concurrent test_irq_count_percpu test_cpu_bringup test_parallel_for_blocking test_parallel_for_idle_wake test_parallel_for_claim_pass
  test_sched_yield_child test_rq_lock_fair test_preempt_enable_point
  test_scan_par test_fsum_par test_runagg_par test_algo_par_bench test_checksum_par test_checksum_par_bench
  test_crcmsb_par test_crcmsb_par_bench test_hash_seq_bench test_qoi_enc_par test_view_over_black test_view_key test_encpar_pcm
  test_deflate_par test_deflate_par_bench test_boxblur_par test_integral_par test_image_par_bench
  test_lru_map_basic test_lru_map_expiry test_lru_map_random test_lru_map_concurrent test_bloom_basic test_bloom_concurrent
  test_cms_zipf test_cms_concurrent test_utf8_valid_par test_base64_par test_text_par_bench test_lcs_par test_lcs_par_bench
  test_roaring_par test_roaring_par_bench test_regex_par test_regex_par_bench test_search_par test_search_par_bench
  test_jsontok_par test_jsontok_par_bench test_zstd_multiframe test_zstd_par_bench test_lz4_frame test_lz4_frame_reference
  test_lz4_par_bench test_zdict_par test_zdict_par_bench test_zdict_train_roundtrip test_zdict_reference_frames
  test_blake2b_vectors test_argon2id_rfc9106 test_argon2id_par_det test_argon2id_bench test_blake3_par test_blake3_par_bench)
# The library benches add about four minutes under host load (the whole
# case took 427 s on 2026-12-03, load 50-60 on 20 cores).
timeout=900
qemu_args() { printf '%s\n' -device virtio-rng-pci; }
check() {
  python3 tools/frame_verify.py "$LOG" || return 1
  # A timeout on the rng queue reset that queue (VIRTIO_F_RING_RESET;
  # virtio-rng is device id 4).
  grep -aqx 'virtio: resetting queue 0 of device 4' "$LOG" || { echo "no rng queue reset"; return 1; }
  python3 tools/serial_stress_check.py "$LOG" || return 1
  local l
  for l in "serial: task line $(printf 'x%.0s' {1..281})" 'serial: irq line A' 'serial: irq line B'; do
    grep -aqxF "$l" "$LOG" || { echo "missing '$l'"; return 1; }
  done
  claim_order || return 1
  python3 tools/symbolize.py --elf "$IMAGE" --folded "$LOG" > "$W/samples.folded" || return 1
  grep -q 'sample_spin' "$W/samples.folded" || { echo "no stack sample names sample_spin"; return 1; }
}
# test_serial_claim: "serial: claim session" before "... log A" before
# "... log B", then fill lines 0..119 once each in order.
claim_order() {
  awk '
    $0 == "serial: claim session" { s = NR }
    $0 == "serial: claim log A" { a = NR }
    $0 == "serial: claim log B" { b = NR }
    /^serial: claim fill / {
      if ($4 != next_fill || NR < b || b == 0) bad = 1
      next_fill++
    }
    END {
      if (!(s && a && b && s < a && a < b) || bad || next_fill != 120) {
        print "test_serial_claim: lines out of order or lost"
        exit 1
      }
    }' next_fill=0 "$LOG"
}
