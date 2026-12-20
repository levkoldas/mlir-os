# Seven rounds of a writer killed with SIGKILL 2-10 s after its first
# acknowledged commit (it prints every acknowledged commit, object snapshot
# and snapshot deletion; waiting for the first ACK line keeps every round
# meaningful on a loaded host, where the start marker could come seconds
# before the first commit and a kill in between left nothing to verify; a
# writer that never acknowledges fails the round at the boot timeout) and a verifier boot that must mount the store, find every
# acknowledged version, read every acknowledged snapshot as its version
# (deleted ones gone), find every transaction group's objects at the
# group's version (multi-shard transactions are all or nothing), every
# folder name the writer kept moving between two shards' directories in
# exactly one of them, and the extent refcounts consistent before and after
# a sweep (tools/store_acks.py hands the list over on the disk "r0acks").
# Rounds 1-5 keep the metadata
# on the disk; rounds 6-7 use a second disk formatted with its metadata on
# a 2 MiB virtio-pmem device (window [8 KiB, 2 MiB); test_pmem_region
# uses the first 8 KiB).  The two chains share no disk and run at once
# (boots=2), each in a work directory of its own ($W/chain1, $W/chain6:
# its store disk); the rounds of a chain stay in order, its disk ageing
# across them.
requires_tests=(test_store_crash)
case_env() { printf '%s\n' MACHINE=q35,accel=kvm,kernel-irqchip=split MEM=1G,maxmem=4G; }
timeout=600
boots=2
logs=()
for it in 1 2 3 4 5 6 7; do logs+=("$OUT/store-crash-w$it.log" "$OUT/store-crash-v$it.log"); done
qemu_args() {
  printf '%s\n' -device virtio-rng-pci
  store_disk 4
}
crash_disk() {
  disk_drive "$1" d1
  printf '%s\n' -device "virtio-blk-pci,drive=d1,serial=r0crash,num-queues=4"
}
# pmem_dev FILE: the 2 MiB virtio-pmem device backed by FILE.
pmem_dev() {
  printf '%s\n' -object "memory-backend-file,id=pmem0,share=on,mem-path=$1,size=2M" \
    -device virtio-pmem-pci,memdev=pmem0,memaddr=4294967296
}
# crash_chain FIRST LAST DISK ACKS [PMEM]: rounds FIRST..LAST in order on
# the crash disk DISK with the acknowledgement disk ACKS (and the pmem
# file PMEM); its summary lines on stdout.
crash_chain() {
  local first=$1 last=$2 disk=$3 acks=$4 pmem=${5:-} it base ackdisk
  W=$W/chain$first
  # Writer and verifier boots run test_store_crash alone: the rest of the
  # suite (timing tests among it) has its own cases and would only delay
  # the writer's start marker or fail a verifier boot.
  [[ $BOOT_APPEND == *' only='* ]] || BOOT_APPEND+=" only=test_store_crash"
  mkdir -p "$W"
  for (( it = first; it <= last; it++ )); do
    mapfile -t base < <(qemu_args; crash_disk "$disk"; [[ -z $pmem ]] || pmem_dev "$pmem")
    boot --kill-at '^ACK [0-9]+ [0-9]+$' $((2 + RANDOM % 9)) \
      "$OUT/store-crash-w$it.log" "$timeout" "$IMAGE" "${base[@]}" || return 1
    python3 tools/store_acks.py merge "$OUT/store-crash-w$it.log" "$acks" || return 1
    mapfile -t ackdisk < <(disk_drive "$acks" d2)
    boot "$OUT/store-crash-v$it.log" "$timeout" "$IMAGE" "${base[@]}" "${ackdisk[@]}" \
      -device virtio-blk-pci,drive=d2,serial=r0acks || return 1
    grep -ah '^STORE CRASH VERIFIED\|^STORE CRASH NAMES\|^killed after' "$OUT/store-crash-w$it.log" "$OUT/store-crash-v$it.log"
    grep -aq '^STORE CRASH VERIFIED acks=.* groups=[1-9]' "$OUT/store-crash-v$it.log" || return 1
    grep -aq '^STORE CRASH NAMES verified=64' "$OUT/store-crash-v$it.log" || return 1
  done
}
run() {
  local p1 p6 s1 s6
  truncate -s 128M "$W/crash.img"
  truncate -s 128M "$W/crash-p.img"
  truncate -s 2M "$W/crash-pmem.img"
  python3 tools/store_acks.py init "$W/acks.img" || return 1
  python3 tools/store_acks.py init "$W/acks-p.img" || return 1
  crash_chain 1 5 "$W/crash.img" "$W/acks.img" > "$W/chain1.out" 2>&1 &
  p1=$!
  crash_chain 6 7 "$W/crash-p.img" "$W/acks-p.img" "$W/crash-pmem.img" > "$W/chain6.out" 2>&1 &
  p6=$!
  wait "$p1"; s1=$?
  wait "$p6"; s6=$?
  cat "$W/chain1.out" "$W/chain6.out" >> "$LOG"
  cp "$W/chain1/disk.mode" "$W/disk.mode" 2>/dev/null
  (( s1 == 0 && s6 == 0 )) &&
    grep -aq '^STORE CRASH VERIFIED acks=[0-9]* snaps=[1-9]' "$OUT/store-crash-v5.log" &&
    grep -aq '^STORE CRASH VERIFIED acks=[0-9]* snaps=[1-9]' "$OUT/store-crash-v7.log"
}
