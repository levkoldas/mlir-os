# Constant-time code check, no boot: tools/ct_check.py disassembles the
# crypto library's secret-handling kernels (field arithmetic, conditional
# swaps and table selects, scalar reduction, P-256 point formulas, the
# bitsliced AES, the software carry-less multiply) in both variants of
# IMAGE (the .x86-64 and .x86-64-v3 ELFs build.sh links next to it) and
# fails on a forward conditional jump beyond each function's reviewed
# allowance of public ones: LLVM can turn a mask over a provably 0/1 secret
# bit back into a branch (SPEC 19.2).  About 2 s.
requires_host() {
  [[ -f $IMAGE.x86-64 && -f $IMAGE.x86-64-v3 ]] ||
    { echo "no $IMAGE.x86-64 / $IMAGE.x86-64-v3 next to the image"; return 1; }
}
# No VM boots: the scheduler reserves the minimum, and the QEMU log the
# virtio check reads is empty.
case_env() { printf '%s\n' CPUS=1 MEM=16M; }
run() {
  : > "$LOG.qemu"
  python3 tools/ct_check.py "$IMAGE.x86-64" "$IMAGE.x86-64-v3" > "$LOG" 2>&1
}
