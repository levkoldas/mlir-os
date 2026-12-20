# Host tuning knobs (tools/lib.sh): the guest RAM is a preallocated memfd
# bound to host node 0 (HOST_MEM=prealloc, HOST_NODE=0) and the vCPUs and an
# IOThread are pinned (PIN_CPUS) to the host CPUs this run may use.  boot
# logs what host_tune read back from the host (taskset -p per thread,
# /proc/PID/smaps and numa_maps of the RAM mapping): every vCPU i on the
# i-th CPU of the list, the IOThread on the next one, the whole 1 GiB
# allocated (resident, or swapped out under host memory pressure) with
# policy bind:0; the guest's tests pass on top.
case_env() {
  printf '%s\n' HOST_MEM=prealloc HOST_NODE=0 "PIN_CPUS=$(taskset -pc $$ | sed 's/.*: //')"
}
# The whole test suite runs on the pinned CPUs, which other work may share.
timeout=420
qemu_args() { printf '%s\n' -object iothread,id=io0; }
check() {
  local cpus n i c kib
  mapfile -t cpus < <(cpu_list "$PIN_CPUS")
  n=${#cpus[@]}
  for (( i = 0; i < ${CPUS:-4}; i++ )); do
    c=${cpus[i % n]}
    grep -aqE "^pin: CPU $i/KVM tid [0-9]+ cpu $c current affinity list: $c\$" "$LOG.host" ||
      { echo "vCPU $i not pinned to CPU $c"; return 1; }
  done
  c=${cpus[${CPUS:-4} % n]}
  grep -aqE "^pin: IO io0 tid [0-9]+ cpu $c current affinity list: $c\$" "$LOG.host" ||
    { echo "IOThread io0 not pinned to CPU $c"; return 1; }
  # Preallocated: the backing file has all its pages (resident or
  # swapped out), and its mapping is bound to node 0.
  kib=$(( $(mem_mib) * 1024 ))
  if ! grep -aqx "hostmem-file: memfd:memory-backend-memfd (deleted) size $kib allocated $kib" "$LOG.host" ||
     ! grep -aqE "^hostmem: memfd:memory-backend-memfd size $kib rss [0-9]+ swap [0-9]+ page 4 policy bind:0\$" "$LOG.host"; then
    echo "guest RAM not preallocated on node 0: $(grep -a '^hostmem' "$LOG.host")"
    return 1
  fi
}
