#!/usr/bin/env bash
# Performance harness (SPEC 43.4): repeated boots of verify cases with host
# counters, reported as median / min / max.
#
#   tools/bench.sh [--warmup N] [--runs N] CASE...
#
# Builds nothing: boots the existing test image (IMAGE, default
# build/out/test/os.elf) through tools/verify.sh, one run of each CASE
# (tools/cases/<case>.sh: its devices, host helpers, namespace and checks,
# so a run whose case fails stops the benchmark) after another, N warmup
# runs first (default 1; their results are discarded: page cache, CPU
# frequency and the host's first-boot costs settle) and then N measured
# runs (default 3).  Every boot of a run has R0_HOSTSTAT set, so
# tools/lib.sh boot records QEMU's argument list and runs
# tools/benchstat.py watch beside it (QEMU thread run/wait time and
# context switches from /proc/PID/task/*/schedstat and status; VM exits
# from perf, KVM's debugfs or QMP query-stats, whichever works first, the
# others' reasons recorded).  The case runs with --jobs 1: one VM per
# boot as far as the case allows (no shards of a shard=1 case), so its
# counters describe one guest.
#
# Output: the host topology and backend report (CPU model, sockets, cores,
# SMT, NUMA nodes, kernel, QEMU version, accelerator, perf_event_paranoid,
# the disk cache/AIO mode of tools/lib.sh disk_mode), one line per run,
# then per case the guest configuration of its boots (vCPUs, memory,
# accelerator, disks, netdevs), a table of every metric (guest-printed
# rates, the guest scheduler's steal and failed-steal counters, the run's
# wall time, host counters) with median, min, max and the per-run values,
# the VM-exit source and why the others were not used; finally one JSON
# line for the topology and one per case and metric (tools/benchstat.py
# report).  Files: build/out/bench/<case>/<run>/ (each run's verify
# output directory, VERIFY_OUT: logs, host counter snapshots, the case's
# work directory), build/out/bench/results.jsonl.
# Costs: (warmup + runs) boots per case; the statistics are O(runs log
# runs) per metric.
# The whole script is one brace group ending in exit: bash parses it
# completely before running any of it, so editing the file while a run
# executes it (a long verify run, a git checkout) cannot change or break
# that run.
{
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source tools/lib.sh

usage() { echo "usage: tools/bench.sh [--warmup N] [--runs N] CASE..." >&2; exit 2; }
warmup=1 runs=3 cases=()
while (( $# )); do
  case $1 in
    --warmup) [[ ${2:-} =~ ^[0-9]+$ ]] || usage; warmup=$2; shift 2 ;;
    --runs) [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || usage; runs=$2; shift 2 ;;
    -*) usage ;;
    *) cases+=("$1"); shift ;;
  esac
done
(( ${#cases[@]} )) || usage
for c in "${cases[@]}"; do
  [[ -f tools/cases/$c.sh ]] || { echo "unknown case $c" >&2; exit 2; }
done
IMAGE=${IMAGE:-build/out/test/os.elf}
[[ -f $IMAGE ]] || { echo "missing $IMAGE; run build/build.sh test" >&2; exit 2; }
OUT=build/out/bench
mkdir -p "$OUT"
# The runs' disks live under $OUT; verify.sh inherits the exported mode.
disk_mode "$OUT" || exit 2
RES=$OUT/results.jsonl
python3 tools/benchstat.py topology "$DISK_MODE" "$RES" || exit 1

total=$((warmup + runs))
for c in "${cases[@]}"; do
  rm -rf "${OUT:?}/$c"
  for (( i = 1; i <= total; i++ )); do
    kind=measured n=$((i - warmup))
    (( i <= warmup )) && kind=warmup n=$i
    rd=$OUT/$c/$kind-$n
    mkdir -p "$rd"
    t0=$(date +%s.%N)
    # The run's own VERIFY_OUT: everything the case writes (serial, QEMU
    # and helper logs, QEMU argument lists, host counter snapshots) lands
    # in $rd.
    R0_HOSTSTAT=1 VERIFY_OUT=$rd tools/verify.sh --jobs 1 "$c" > "$rd/verify.out" 2>&1
    st=$?
    t1=$(date +%s.%N)
    awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.3f\n", b - a }' > "$rd/wall_s"
    verdict=$(grep -m1 -E '^(PASS|FAIL|SKIP) ' "$rd/verify.out")
    echo "$c $kind run $n: $(<"$rd/wall_s") s: ${verdict:-no verdict}"
    if (( st != 0 )) || [[ $verdict != PASS* ]]; then
      echo "bench: case $c did not pass (see $rd/verify.out and $rd/$c.*)" >&2
      cat "$rd/verify.out" >&2
      exit 1
    fi
    if [[ $kind == measured ]]; then
      python3 tools/benchstat.py metrics "$c" "$n" "$rd" >> "$RES" || exit 1
    fi
  done
done
python3 tools/benchstat.py report "$RES"
exit
}
