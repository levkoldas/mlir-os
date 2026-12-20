#!/usr/bin/env bash
# Verify driver: boots the test image once per case and checks the result.
#
#   tools/verify.sh [--jobs N] [CASE...]
#
# The cases are the files tools/cases/<name>.sh (no CASE: all of them).
# Prints "PASS <case> (...)", "SKIP <case> (<reason>)" or "FAIL <case>
# (...)" per case as it finishes (a case with disks adds its host disk
# mode, tools/lib.sh disk_mode, chosen once per run), then a summary
# counting passed, skipped and failed cases apart (a skipped case is not a
# pass); exits 1 when any case failed.  Logs: build/out/verify/<case>.log
# (serial console; for a sharded case the concatenation of its
# <case>.shard<i>.log), <case>.helper (host helper output), <case>.d/ (the
# case's disks, sockets and captures); VERIFY_OUT=<dir> puts all of them
# (and the run's port registry and durations file) in <dir> instead of
# build/out/verify, so separate runs (build.sh pgo profiling several cases)
# keep apart.  IMAGE / PROD_IMAGE override the
# test image (build/out/test/os.elf) / production image (build/out/os.elf);
# VERIFY_SECONDS the per-boot limit (default 180, a case may set its own
# `timeout`); VERIFY_TEST_TIMEOUT_MS raises every guest test's watchdog
# limit (default 60 s or its `test.timeout_ms`) to at least that many ms
# (boot argument test_timeout_ms=, for loaded hosts).
#
# Preflight (seconds, before any boot): tools/selftest.py tests the host
# libraries (a failure ends the run, exit 2), and tools/case_check.py
# checks that every case's requires_tests are tests its boots select
# (test.cases naming the boot's case, or generic in a suite=full case) and
# that every line its case file greps for which a guest test prints is
# printed by a selected test; a case failing it is FAILed at once and not
# started.
#
# Scheduling: the cases run concurrently, as many as the host holds.  The
# capacity is the CPUs this driver may use (nproc), the memory available
# at its start (MemAvailable) and a VM count (--jobs N, else one per CPU,
# which the CPU bound reaches first).  A case reserves CPUS x VMs CPUs and
# MEM x VMs memory (its case_env, default 4 CPUs and 1G as tools/lib.sh
# qemu_base), VMs being the boots it runs at once (boots=, default 1) or
# its shard count; an exclusive=1 case reserves the whole host and so runs
# alone; a reservation beyond the host is cut to it (the case runs alone).
# Order: longest estimated duration first (LPT, Graham, SIAM J. Appl.
# Math. 17(2), 1969: makespan within 4/3 - 1/(3m) of optimal on m
# identical machines), the estimate being the case's last passing wall
# time (<VERIFY_OUT>/durations, written as cases pass, not under
# R0_ONLY) or else its per-boot timeout.  Admission is first fit in that
# order with EASY backfilling (Lifka 1995; Mu'alem & Feitelson, IEEE TPDS
# 12(6), 2001): a blocked head of the queue holds a reservation at the
# time the running cases' estimated ends free enough for it, and a later
# case starts now only if it fits now and either ends before that time or
# fits in what the head leaves spare -- so a large case (smt's 8 CPUs, a
# sharded or exclusive case) is never starved by a stream of small ones.
# Cost: O(cases log cases) to order, O(queue + running log running) per
# case start or end.  --jobs 1 runs one VM at a time (a sequential run;
# a case booting concurrently still does).
#
# Sharding (Bazel shard_count): a case with shard=1 (base) runs as K
# concurrent boots, K = min(host CPUs / CPUS, available MiB / MEM, VM
# cap) >= 1, boot argument shard=i/K; guest/test/runner.mlir runs the
# selected tests of rank r mod K = i in boot i and the `test.exclusive`
# ones (timing-sensitive or stateful, r0-gen tests) in boot 0, so the
# shards together run exactly the unsharded test set; requires_tests and
# virtio_clean apply to every shard log, check() reads LOG, their
# concatenation, and the PASS line sums the shards' TESTS PASSED counts.
#
# Measurements (20-CPU host shared with other builds, load average
# 21-34, 2026-12-03): base sharded K = 2 (--jobs 2) 41-53 s wall, median
# 51 s, against 83-89 s, median 83 s, unsharded (--jobs 1): 1.63x, three
# rounds each, alternating.
#
# Process lifetime: nothing a run starts outlives it, on every exit path
# (pass, fail, boot timeout, helper failure, SIGINT / SIGTERM / SIGHUP of
# this driver, --jobs).  Each case runs as a process of its own
# (`tools/verify.sh --run-case NAME`, internal) whose environment carries
# R0_VERIFY_RUN=<run id> and R0_VERIFY_CASE=<run id>/<case>; everything it
# starts inherits both, whatever session or parent it ends up in (QEMU
# runs in a session of its own), so tools/check_no_leaks.sh finds and
# terminates the case's processes by that tag (SIGTERM, SIGKILL after 5 s)
# when the case ends, however it ends (its EXIT trap; SIGTERM / SIGHUP
# run it too).  The driver then checks that nothing of the case is left
# (a survivor fails the case and is killed) and removes the case's
# TMPDIR, build/out/verify/<case>.tmp, where its mktemp and Python
# tempfile files went; at the end, or when it is interrupted (it
# terminates the whole run first, the running cases fail), it checks the
# whole run the same way: a survivor fails the run ("processes LEAKED").
# Parent-death signals (setpriv --pdeathsig, tools/lifeline.py in the
# Python helpers) end a case, its QEMU and its helpers when their parent
# dies without any trap running (SIGKILL).
#
# A case file defines (all functions run with W = its work directory, LOG =
# its serial log, HLOG = its helper log, IMAGE, PY = the venv python and
# PORT = its allocated host ports):
#   qemu_args()       extra QEMU arguments, one per line
#   case_env()        optional: KEY=VALUE lines exported for its QEMU
#                     (MACHINE, CPU, MEM, CPUS, SERIAL_IN; see
#                     tools/lib.sh)
#   helper()          optional: host side, run in the background with
#                     output to HLOG; the case boots once it printed READY,
#                     and a helper exiting nonzero ends the boot (FAIL);
#                     background services it leaves running (a server the
#                     guest uses until the end) last until the case's
#                     teardown; check() / run() get its status from
#                     helper_wait (tools/lib.sh)
#   check()           optional: after the boot; nonzero fails the case
#   run()             optional: replaces the single boot (cases that boot
#                     several times or the production image)
#   requires_tests=(...)  tests that must report "TEST <name> ok" in the
#                     case's logs; a test that was skipped or did not run
#                     fails the case
#   requires_host()   optional: checks a host prerequisite the case cannot
#                     run without (e.g. free 2 MiB host pages); nonzero
#                     with a reason on stdout skips the case (SKIP verdict,
#                     not a failure) before anything starts
#   ports=(KIND:NAME ...) optional: host ports (tcp, udp, both: TCP and UDP
#                     on one number, vsock) or a
#                     vsock guest CID (cid) the case needs; PORT[NAME] holds
#                     the value (tools/hostpeer.py ports: free when
#                     allocated and never shared with another case of this
#                     run)
#   logs=(...)        optional: every serial log the case produced (default
#                     LOG); virtio_clean and requires_tests apply to them
#   timeout=N         optional: per-boot limit in seconds
#   netns=1           optional: the case runs inside a private network
#                     namespace with tap0 (tools/netns_tcp.sh)
#   boot_args=(...)   optional: extra guest command-line words (kernel
#                     parameters such as iommu.strict=1)
#   exclusive=1       optional: timing-sensitive, the case runs alone on
#                     the host (hpet-clock, lapic-oneshot, tcp-bbr,
#                     quic-bbr, gpu-wayland)
#   boots=N           optional: run() keeps N boots running at once
#                     (`boot ... &` with distinct logs, disks, sockets and
#                     ports; cpu-variants, https, store-crash, scmi,
#                     cons-emerg, slab-guard); the scheduler reserves N VMs
#   shard=1           optional: the single boot may be split into
#                     concurrent shards (above); only for a case without
#                     run(), helper() and ports whose qemu_args() holds no
#                     per-boot state (disks, sockets)
#   image=PATH        optional: the single boot (or its shards) boots PATH
#                     instead of IMAGE; a missing PATH fails the case (pgo:
#                     the image build.sh pgo made)
#   tests_of=NAME     optional: the guest selects the tests of case NAME
#                     (boot argument case=NAME; pgo runs base's tests)
#   suite=full        optional: the boot also runs the generic tests (no
#                     test.cases list): base and the cases that change the
#                     environment every generic test runs under (CPU model,
#                     clock, topology, DMA translation and interrupt
#                     remapping, concurrent devices).  Default suite=own,
#                     boot argument suite=own: only the tests whose
#                     test.cases names the case run, so a device case does
#                     not repeat the generic suite base already runs.
# Every boot gets the command line "case=<name> ports=<NAME>=<value>,..."
# followed by suite=own unless suite=full, the case's boot_args (and
# shard=i/K in a shard)
# (BOOT_APPEND, tools/lib.sh): the test runner selects the tests by case
# (guest/test/runner.mlir) and the tests find their host ports there
# (guest/test/hostenv.mlir).
#
# Kept serial for data dependencies: a case's boots that share state stay
# in order -- https boots 1 and 2 (boot 2 must find boot 1's identity on
# disk A), the rounds within each store-crash chain (the disk ages across
# them), store-recovery's boots and vmgenid's (each continues the
# previous boot's disk or VM state).
# The whole script is one brace group ending in exit: bash parses it
# completely before running any of it, so editing the file while a run
# executes it (a long verify run, a git checkout) cannot change or break
# that run.
{
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source tools/lib.sh

IMAGE=${IMAGE:-build/out/test/os.elf}
PROD_IMAGE=${PROD_IMAGE:-build/out/os.elf}
# Absolute: the case processes and QEMU run with other working paths.
OUT=$(realpath -m "${VERIFY_OUT:-build/out/verify}")
PY=build/out/venv/bin/python
REGISTRY=$OUT/ports.registry
mkdir -p "$OUT"
[[ -f $IMAGE ]] || { echo "missing $IMAGE; run build/build.sh test" >&2; exit 2; }
[[ -r /dev/kvm ]] || { echo "/dev/kvm is not readable" >&2; exit 2; }
# Helpers needing aioquic / cryptography run in the pinned venv.
[[ -x $PY ]] || { echo "missing $PY; run build/build.sh venv" >&2; exit 2; }
command -v setpriv > /dev/null || { echo "setpriv (util-linux) not found" >&2; exit 2; }

# required_ok: every test in requires_tests printed "TEST <name> ok" in one
# of the logs; prints the first one that did not.
required_ok() {
  local t
  for t in "${requires_tests[@]}"; do
    if ! grep -aqx "TEST $t ok" "${logs[@]}" 2>/dev/null; then
      echo "$t"
      return 1
    fi
  done
}

# case_vars NAME: the case's paths and the defaults of every case-file
# variable (header), for the case process and for case_info.
case_vars() {
  W=$OUT/$1.d LOG=$OUT/$1.log HLOG=$OUT/$1.helper
  requires_tests=() ports=() logs=("$LOG") timeout=${VERIFY_SECONDS:-180} netns=0 boot_args=()
  exclusive=0 boots=1 shard=0 image='' tests_of='' suite=own
  declare -gA PORT=()
}

# shard_boot K QEMU ARGS...: the case's boot as K concurrent boots, boot
# argument shard=i/K each (guest/test/runner.mlir), serial logs
# $OUT/<case>.shard<i>.log (logs); LOG becomes their concatenation, so a
# case's check() reads every shard's output.  Fails when any shard failed.
shard_boot() {
  local k=$1 i p st=0 pids=()
  shift
  logs=()
  for (( i = 0; i < k; i++ )); do
    logs+=("$OUT/$name.shard$i.log")
    BOOT_APPEND="$BOOT_APPEND shard=$i/$k" boot "${logs[i]}" "$timeout" "$IMAGE" "$@" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || st=1; done
  cat "${logs[@]}" > "$LOG"
  return "$st"
}

# run_case NAME: one case, in the case process; prints its verdict line
# first, then the details of a failure.
run_case() {
  local name=$1
  case_vars "$name"
  rm -rf "$W" "$LOG" "$LOG.qemu" "$HLOG" "$OUT/$name".shard*.log "$OUT/$name".shard*.log.qemu
  mkdir -p "$W"
  # shellcheck source=/dev/null
  source "tools/cases/$name.sh" || { echo "FAIL $name (case file)"; return 1; }
  # A multi-boot case's logs from an earlier run: a boot that does not run
  # this time (an earlier boot failed) must leave no log behind, or its old
  # TEST lines would be reported (and checked) as this run's.
  local stale
  for stale in "${logs[@]}"; do rm -f "$stale" "$stale.qemu"; done
  if (( shard )) && { declare -F run > /dev/null || declare -F helper > /dev/null || (( ${#ports[@]} )); }; then
    echo "FAIL $name (case file: shard=1 with run(), helper() or ports)"
    return 1
  fi
  if declare -F requires_host > /dev/null; then
    local unmet
    unmet=$(requires_host) || { echo "SKIP $name ($unmet)"; return 0; }
  fi
  if [[ -n $image ]]; then
    [[ -f $image ]] || { echo "FAIL $name (missing $image)"; return 1; }
    IMAGE=$image
  fi
  local kv list=
  if (( ${#ports[@]} )); then
    local alloc
    mapfile -t alloc < <(python3 tools/hostpeer.py ports "$REGISTRY" "${ports[@]}")
    (( ${#alloc[@]} == ${#ports[@]} )) || { echo "FAIL $name (port allocation)"; return 1; }
    for kv in "${alloc[@]}"; do
      # shellcheck disable=SC2034 # read by the case file's functions
      PORT[${kv%%=*}]=${kv#*=}
      list+=${list:+,}$kv
    done
  fi
  # R0_ONLY=test_a,test_b: development loop, only those tests run (the
  # case's requires_tests check then fails for the others by design).
  [[ $suite == own || $suite == full ]] || { echo "FAIL $name (case file: suite=$suite is not own or full)"; return 1; }
  local own=
  [[ $suite == own ]] && own=" suite=own"
  export BOOT_APPEND="case=${tests_of:-$name}${list:+ ports=$list}$own${boot_args[*]:+ ${boot_args[*]}}${R0_ONLY:+ only=$R0_ONLY}${VERIFY_TEST_TIMEOUT_MS:+ test_timeout_ms=$VERIFY_TEST_TIMEOUT_MS}"
  local envs=()
  if declare -F case_env > /dev/null; then
    mapfile -t envs < <(case_env)
    (( ${#envs[@]} )) && export "${envs[@]}"
  fi
  local why='' helper_pid=''
  if declare -F helper > /dev/null; then
    # helper()'s process outlives a successful helper() while background
    # services it started (a DNS server, a relay) still run: they keep
    # their parent (and parent-death signal) until the teardown below.
    # helper_exit / helper_wait (tools/lib.sh) read the status helper()
    # returned with.
    ( helper; st=$?; echo "$st" > "$TMPDIR/helper.status"; (( st != 0 )) || wait; exit "$st" ) > "$HLOG" 2>&1 &
    helper_pid=$!
    wait_ready "$HLOG" 30 "$helper_pid" 2>> "$LOG" || why="helper not ready"
  fi
  if [[ -z $why ]]; then
    if declare -F run > /dev/null; then
      run || why="run failed"
    else
      local args shards=${R0_VERIFY_SHARDS:-1}
      mapfile -t args < <(qemu_args)
      if (( shard && shards > 1 )); then
        shard_boot "$shards" "${args[@]}" || why="boot failed"
      else
        boot "$LOG" "$timeout" "$IMAGE" "${args[@]}" || why="boot failed"
      fi
    fi
  fi
  if [[ -z $why ]] && declare -F check > /dev/null; then
    check >> "$W/check.out" 2>&1 || why="check failed"
  fi
  local l missing
  for l in "${logs[@]}"; do
    [[ -n $why ]] || virtio_clean "$l" > /dev/null || why="virtio core report in $l"
  done
  if [[ -z $why ]]; then
    missing=$(required_ok) || why="required test $missing did not pass"
  fi
  # Teardown: the helper, its services and anything else the case started
  # end here; a process surviving even SIGKILL fails the case.
  local leaked
  leaked=$(tools/check_no_leaks.sh --kill "R0_VERIFY_CASE=$R0_VERIFY_CASE") ||
    why=${why:-"processes survived the teardown"}
  local disk=
  [[ -s $W/disk.mode ]] && disk="; disk $(<"$W/disk.mode")"
  if [[ -z $why ]]; then
    local summary
    if (( shard && ${R0_VERIFY_SHARDS:-1} > 1 )); then
      summary=$(awk '/^TESTS PASSED/ { n += $3; s += $5; k++ }
        END { printf "TESTS PASSED %d skipped %d in %d shards", n, s, k }' "${logs[@]}")
    else
      summary=$(grep -ah -m1 -E '^(TESTS PASSED|shell_drive: all)' "${logs[@]}" "$HLOG" 2>/dev/null | tail -1)
    fi
    echo "PASS $name ($summary$disk)"
  else
    echo "FAIL $name ($why; logs: $OUT/$name.*$disk)"
    grep -ah -E '^TEST .* (FAIL|SKIP)|^TESTS|^timeout' "${logs[@]}" 2>/dev/null | head -20
    [[ -s $W/check.out ]] && tail -20 "$W/check.out"
    [[ -n $leaked ]] && echo "$leaked"
    return 1
  fi
}

# The case process: `tools/verify.sh --run-case NAME`, started by the
# driver below with R0_VERIFY_CASE and TMPDIR set (inside
# `unshare -rn tools/netns_tcp.sh` for a netns case).  Whatever ends it
# (the case's end, an error, SIGTERM / SIGHUP from the driver or the
# parent-death signal when the driver dies) its EXIT trap terminates
# every process the case started and removes its TMPDIR.  (SIGINT is
# ignored: the case runs as an asynchronous job of the driver, which
# handles the terminal's ^C.)
# shellcheck disable=SC2329 # a trap handler
case_signal() {
  echo "FAIL $CASE (interrupted by SIG$1)"
  exit $((128 + $(kill -l "$1")))
}
# shellcheck disable=SC2329 # a trap handler
case_exit() {
  local st=$?
  trap - EXIT
  trap '' TERM HUP
  tools/check_no_leaks.sh --kill "R0_VERIFY_CASE=$R0_VERIFY_CASE" > /dev/null
  rm -rf "$TMPDIR"
  exit "$st"
}
if [[ ${1:-} == --run-case ]]; then
  CASE=$2
  if [[ ${R0_VERIFY_CASE:-} != */"$CASE" || ${TMPDIR:-} != "$OUT/$CASE.tmp" ]]; then
    echo "FAIL $CASE (--run-case is the driver's: R0_VERIFY_CASE / TMPDIR not set for it)"
    exit 2
  fi
  trap case_exit EXIT
  trap 'case_signal TERM' TERM
  trap 'case_signal HUP' HUP
  run_case "$CASE"
  exit
fi

# The driver.  R0_VERIFY_RUN=<driver pid>-<ns> tags every process of this
# run (tools/check_no_leaks.sh), the driver included: it re-executes itself
# once with the tag in its environment (a process's /proc environ is the
# one it was exec'd with), before anything starts.  So a helper's parent
# always carries the tag (tools/lifeline.py tells an orphan by its absence).
if [[ ${R0_VERIFY_RUN:-} != "$$-"* ]]; then
  R0_VERIFY_RUN=$$-$(date +%s%N) exec bash tools/verify.sh "$@"
fi
RUN=$R0_VERIFY_RUN
DURATIONS=$OUT/durations
declare -A running=()

# Scheduler state (see the header): per case its estimated duration (s),
# its reservation (host CPUs, MiB, VMs) and its shard count; per running
# case process its start and estimated end (SECONDS); the reserved totals.
declare -A est=() ncpu=() nmem=() nvm=() nshard=() nnetns=() dur=() rstart=() rend=()
used_cpu=0 used_mem=0 used_vm=0

# finish_case PID STATUS: the case process PID ended with STATUS; prints
# its result, failing it when it left no verdict or when processes of it
# outlived it (they are killed then).  Releases its reservation and, for
# a pass (not under R0_ONLY), records its wall time in DURATIONS.
finish_case() {
  local pid=$1 st=$2 c=${running[$1]} res=$OUT/${running[$1]}.result leaks
  unset "running[$pid]"
  (( used_cpu -= ncpu[$c], used_mem -= nmem[$c], used_vm -= nvm[$c] ))
  grep -qE '^(PASS|FAIL|SKIP) ' "$res" ||
    echo "FAIL $c (case process ended with status $st without a verdict)" >> "$res"
  if ! leaks=$(tools/check_no_leaks.sh "R0_VERIFY_CASE=$RUN/$c"); then
    { echo "FAIL $c (processes outlived the case, killed now)"; grep -v '^PASS ' "$res"; echo "$leaks"; } > "$res.new"
    mv "$res.new" "$res"
    tools/check_no_leaks.sh --kill "R0_VERIFY_CASE=$RUN/$c" > /dev/null
  fi
  rm -rf "$OUT/$c.tmp"
  if [[ -z ${R0_ONLY:-} ]] && grep -q '^PASS ' "$res"; then
    dur[$c]=$(( SECONDS - rstart[$pid] ))
    save_durations
  fi
  unset "rstart[$pid]" "rend[$pid]"
  cat "$res"
}

# DURATIONS: "<case> <seconds>" per line, the wall time of the case's last
# pass (with the shard count it ran with); replaced atomically.
load_durations() {
  local c d
  [[ -f $DURATIONS ]] || return 0
  while read -r c d; do
    [[ -n $c && $d =~ ^[0-9]+$ ]] && dur[$c]=$d
  done < "$DURATIONS"
}
save_durations() {
  local c
  for c in "${!dur[@]}"; do echo "$c ${dur[$c]}"; done | sort > "$DURATIONS.new" &&
    mv "$DURATIONS.new" "$DURATIONS"
}

# leak_check_run: nothing of this run is left (killed and listed when
# something is).
leak_check_run() {
  local leaks
  leaks=$(tools/check_no_leaks.sh "R0_VERIFY_RUN=$RUN") && return 0
  echo "verify: processes of this run outlived it (killed now):"
  echo "$leaks"
  tools/check_no_leaks.sh --kill "R0_VERIFY_RUN=$RUN" > /dev/null
  return 1
}

# abort SIG: the driver got SIG: every process of the run is terminated
# (the cases' own teardowns run on their SIGTERM), the running cases fail.
# shellcheck disable=SC2329 # a trap handler
abort() {
  local sig=$1 pid st
  trap '' INT TERM HUP
  echo "verify: SIG$sig, stopping ${#running[@]} running case(s)"
  tools/check_no_leaks.sh --kill "R0_VERIFY_RUN=$RUN" > /dev/null
  for pid in "${!running[@]}"; do
    wait "$pid"
    st=$?
    finish_case "$pid" "$st"
  done
  leak_check_run
  echo "verify: interrupted by SIG$sig"
  exit $((128 + $(kill -l "$sig")))
}
trap 'abort INT' INT
trap 'abort TERM' TERM
trap 'abort HUP' HUP

# The harness's own libraries (tools/selftest.py, about a second): a
# broken helper library fails the run before any boot.
python3 tools/selftest.py > "$OUT/selftest.log" 2>&1 ||
  { cat "$OUT/selftest.log" >&2; echo "verify: tools/selftest.py failed" >&2; exit 2; }

# Host cache and AIO mode of every disk (exported to the cases).
disk_mode "$OUT" || exit 2

jobs=
cases=()
while (( $# )); do
  case $1 in
    --jobs) jobs=$2; shift 2 ;;
    --jobs=*) jobs=${1#--jobs=}; shift ;;
    -*) echo "usage: tools/verify.sh [--jobs N] [CASE...]" >&2; exit 2 ;;
    *) cases+=("$1"); shift ;;
  esac
done
[[ -z $jobs || $jobs =~ ^[1-9][0-9]*$ ]] || { echo "--jobs: not a positive number: $jobs" >&2; exit 2; }
if (( ! ${#cases[@]} )); then
  for f in tools/cases/*.sh; do cases+=("$(basename "$f" .sh)"); done
fi
for c in "${cases[@]}"; do
  [[ -f tools/cases/$c.sh ]] || { echo "unknown case $c" >&2; exit 2; }
done
: > "$REGISTRY"

# Host capacity: the CPUs this driver may run on, the memory available
# now, and the VM cap (--jobs; else one VM per host CPU, never reached
# before the CPU bound).
host_cpus=$(nproc)
host_mem=$(awk '/^MemAvailable:/ { print int($2 / 1024) }' /proc/meminfo)
max_vm=${jobs:-$host_cpus}

# case_info NAME: two lines of the case file, read in a subshell:
# "<cpus> <MiB> <timeout> <exclusive> <boots> <shard> <netns>" (its
# case_env with the case's paths; CPUS / MEM default 4 / 1G as
# tools/lib.sh qemu_base, their leading number and size) and
# "<case> <suite> <boot case> <required test>..." for tools/case_check.py;
# nothing printed for a case file that fails to load (the case process
# then fails it).
case_info() (
  case_vars "$1"
  # shellcheck source=/dev/null
  source "tools/cases/$1.sh" > /dev/null 2>&1 || exit 1
  local envs=() kv CPUS=4 MEM=1G
  if declare -F case_env > /dev/null; then mapfile -t envs < <(case_env 2>/dev/null); fi
  for kv in "${envs[@]}"; do
    case $kv in
      CPUS=*) CPUS=${kv#CPUS=} ;;
      MEM=*) MEM=${kv#MEM=} ;;
    esac
  done
  CPUS=${CPUS%%[!0-9]*} MEM=${MEM%%,*}
  echo "${CPUS:-4} $(mem_mib) $timeout $exclusive $boots $shard $netns"
  echo "$1 $suite ${tests_of:-$1} ${requires_tests[*]}"
)

# Each case's reservation: CPUS x VMs host CPUs, MEM x VMs MiB and VMs, for
# VMs = its concurrent boots (boots=), or for a shard=1 case the shard
# count K = min(host CPUs / CPUS, MiB / MEM, VM cap), at least 1; an
# exclusive case reserves the whole host; a reservation larger than the
# host is cut to it (the case then runs alone).  Its estimate is its
# recorded duration, else its per-boot timeout.
load_durations
info=() reqs=()
for c in "${cases[@]}"; do
  # (read empties every name when case_info printed nothing)
  { read -r vcpus vmem tmo excl nboot shard ns; read -r rq; } < <(case_info "$c")
  [[ -n ${rq:-} ]] && reqs+=("$rq")
  : "${vcpus:=4}" "${vmem:=1024}" "${tmo:=180}" "${excl:=0}" "${nboot:=1}" "${shard:=0}" "${ns:=0}"
  nnetns[$c]=$ns
  nshard[$c]=1
  vms=$nboot
  if (( shard )); then
    k=$(( host_cpus / vcpus ))
    (( vmem > 0 && host_mem / vmem < k )) && k=$(( host_mem / vmem ))
    (( max_vm < k )) && k=$max_vm
    (( k < 1 )) && k=1
    nshard[$c]=$k vms=$k
  fi
  ncpu[$c]=$(( vcpus * vms )) nmem[$c]=$(( vmem * vms )) nvm[$c]=$vms
  (( ncpu[$c] > host_cpus || excl )) && ncpu[$c]=$host_cpus
  (( nmem[$c] > host_mem || excl )) && nmem[$c]=$host_mem
  (( nvm[$c] > max_vm || excl )) && nvm[$c]=$max_vm
  est[$c]=${dur[$c]:-$tmo}
  info+=("${est[$c]} $c")
done
# Preflight (seconds, before any boot): a case requiring a test its boots
# do not select (test.cases, suite=own; tools/case_check.py) fails now
# instead of after its boot.
declare -A badcase=()
while read -r _ c why; do
  c=${c%:}
  [[ -n ${badcase[$c]:-} ]] || echo "FAIL $c (required test not selected for the case: $why)" > "$OUT/$c.result"
  badcase[$c]=1
done < <(printf '%s\n' "${reqs[@]}" | python3 tools/case_check.py)
for c in "${!badcase[@]}"; do cat "$OUT/$c.result"; done
# LPT order: longest estimate first (ties by name).
queue=()
while read -r c; do
  [[ -n ${badcase[$c]:-} ]] || queue+=("$c")
done < <(printf '%s\n' "${info[@]}" | sort -k1,1nr -k2,2 | cut -d' ' -f2)
echo "verify: ${#cases[@]} case(s) on $host_cpus CPUs, $host_mem MiB available, at most $max_vm VMs at once"

# start_case NAME: the case process in the background (its own TMPDIR,
# tagged R0_VERIFY_CASE, its shard count, SIGTERM when this driver dies),
# holding its reservation; returns 1 when the case was decided without
# starting (SKIP).
start_case() {
  local c=$1 res=$OUT/$1.result cmd=(bash tools/verify.sh --run-case "$1")
  if (( nnetns[$c] )); then
    if ! unshare -rn true 2>/dev/null; then
      echo "SKIP $c (no unprivileged user+network namespace: unshare -rn failed)" | tee "$res"
      return 1
    fi
    cmd=(unshare -rn tools/netns_tcp.sh "${cmd[@]}")
  fi
  rm -rf "$OUT/$c.tmp"
  mkdir -p "$OUT/$c.tmp"
  R0_VERIFY_CASE=$RUN/$c TMPDIR=$OUT/$c.tmp R0_VERIFY_SHARDS=${nshard[$c]} \
    setpriv --pdeathsig TERM "${cmd[@]}" > "$res" 2>&1 &
  running[$!]=$c rstart[$!]=$SECONDS rend[$!]=$(( SECONDS + est[$c] ))
  (( used_cpu += ncpu[$c], used_mem += nmem[$c], used_vm += nvm[$c] ))
}

# fits NAME [CPUS MIB VMS]: the case's reservation fits in what is free
# (or in the given spare capacity).
fits() {
  local c=$1
  (( ncpu[$c] <= ${2:-$(( host_cpus - used_cpu ))} &&
     nmem[$c] <= ${3:-$(( host_mem - used_mem ))} &&
     nvm[$c] <= ${4:-$(( max_vm - used_vm ))} ))
}

# schedule: starts every queued case that may start now; EASY backfilling
# (Lifka 1995; Mu'alem & Feitelson, IEEE TPDS 12(6), 2001) over the LPT
# queue: the head starts as soon as its reservation fits (an empty host
# always fits it); while it waits, it holds a reservation at the shadow
# time, when the running cases' estimated ends free enough for it, and a
# later case starts now only when it fits now and either ends (by its
# estimate) before the shadow time or fits in what the head leaves spare
# then.  O(queue + running log running) per call.
schedule() {
  local head now e p c xc xm xv shadow rest
  while (( ${#queue[@]} )); do
    head=${queue[0]}
    if (( ! ${#running[@]} )) || fits "$head"; then
      queue=("${queue[@]:1}")
      start_case "$head"
      continue
    fi
    now=$SECONDS shadow=$SECONDS
    xc=$(( host_cpus - used_cpu )) xm=$(( host_mem - used_mem )) xv=$(( max_vm - used_vm ))
    while read -r e p; do
      fits "$head" "$xc" "$xm" "$xv" && break
      c=${running[$p]}
      (( xc += ncpu[$c], xm += nmem[$c], xv += nvm[$c], shadow = e > now ? e : now ))
    done < <(for p in "${!running[@]}"; do echo "${rend[$p]} $p"; done | sort -n)
    (( xc -= ncpu[$head], xm -= nmem[$head], xv -= nvm[$head] ))
    rest=()
    for c in "${queue[@]:1}"; do
      if fits "$c" && { (( now + est[$c] <= shadow )) || fits "$c" "$xc" "$xm" "$xv"; }; then
        (( now + est[$c] <= shadow )) || (( xc -= ncpu[$c], xm -= nmem[$c], xv -= nvm[$c] ))
        start_case "$c"
      else
        rest+=("$c")
      fi
    done
    queue=("$head" "${rest[@]}")
    return
  done
}

# reap_one: waits for the next case process to end and finishes it.
reap_one() {
  local pid='' st
  wait -n -p pid "${!running[@]}"
  st=$?
  [[ -n $pid ]] && finish_case "$pid" "$st"
}

while (( ${#queue[@]} )); do
  schedule
  (( ${#running[@]} )) && reap_one
done
while (( ${#running[@]} )); do reap_one; done

failed=() skipped=()
for c in "${cases[@]}"; do
  if grep -q '^SKIP ' "$OUT/$c.result"; then
    skipped+=("$c")
  elif ! grep -q '^PASS ' "$OUT/$c.result"; then
    failed+=("$c")
  fi
done
leaked=0
leak_check_run || leaked=1
passed=$(( ${#cases[@]} - ${#failed[@]} - ${#skipped[@]} ))
summary="verify: $passed of ${#cases[@]} passed${skipped[*]:+, ${#skipped[@]} SKIPPED (not run: ${skipped[*]})}"
(( leaked )) && summary+=", processes LEAKED"
if (( ${#failed[@]} )); then
  echo "$summary, ${#failed[@]} FAILED: ${failed[*]}"
  exit 1
fi
echo "$summary"
(( ! leaked ))
exit
}
