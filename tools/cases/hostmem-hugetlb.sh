# HOST_MEM=hugetlb (tools/lib.sh): the guest RAM is a memfd of host 2 MiB
# pages, vCPUs pinned as in the hostmem case.  Skipped (requires_host) when
# the host's 2 MiB page pool has fewer free pages than the 1 GiB guest needs
# (vm.nr_hugepages).  host_tune's report must show the RAM mapping with a
# 2048 KiB page size.
requires_host() {
  local free
  free=$(cat /sys/kernel/mm/hugepages/hugepages-2048kB/free_hugepages 2>/dev/null || echo 0)
  (( free >= $(mem_mib) / 2 )) || { echo "$free free 2 MiB host pages, need $(( $(mem_mib) / 2 ))"; return 1; }
}
case_env() {
  printf '%s\n' HOST_MEM=hugetlb "PIN_CPUS=$(taskset -pc $$ | sed 's/.*: //')"
}
qemu_args() { :; }
check() {
  grep -aqE "^hostmem: memfd:memory-backend-memfd size $(( $(mem_mib) * 1024 )) rss [0-9]+ swap [0-9]+ page 2048 policy " "$LOG.host" ||
    { echo "guest RAM not on 2 MiB host pages: $(grep -a '^hostmem:' "$LOG.host")"; return 1; }
  grep -aqE '^pin: CPU 0/KVM tid [0-9]+ cpu ' "$LOG.host"
}
