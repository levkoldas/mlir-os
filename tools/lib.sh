# shellcheck shell=bash
# Shared QEMU and verify-case helpers for tools/run.sh, tools/verify.sh and
# the case files tools/cases/*.sh (sourced).
#
# Design: one boot primitive covers every way a case runs QEMU (test
# verdict, production image exiting by itself, a writer killed at a random
# point); readiness is a "READY" line a helper prints, never a sleep; every
# wait is bounded.
#
#   qemu_base IMAGE [CASE ARGS...]   print the common QEMU argument list
#       (environment: MACHINE, CPU (-cpu model, default host), MEM, CPUS;
#       REBOOT_OK=1 leaves out -no-reboot, so a guest reset restarts the
#       VM instead of ending QEMU; the host tuning knobs below).  CASE ARGS
#       are only inspected: when they give the guest RAM themselves
#       (-numa ...,memdev=) no machine memory backend is added.
#   boot [--exit | --kill-at REGEX SECONDS] LOG TIMEOUT IMAGE [QEMU ARGS...]
#       boots IMAGE in its own session, serial output to LOG (input from
#       $SERIAL_IN, default /dev/null; guest command line $BOOT_APPEND when
#       set), QEMU's own messages (stderr) to LOG.qemu, and stops it after
#       TIMEOUT seconds.  Two files because QEMU writes the guest's serial
#       output as the UART sends it: a QEMU message (e.g. a device's
#       warning when the guest configures it) written into the same file
#       would land in the middle of a guest line and break every check
#       that matches whole lines.
#       Default: the test image's verdict; stops at the first "TESTS
#       PASSED"/"TESTS FAILED" line and returns 0 only for TESTS PASSED and
#       an isa-debug-exit status 0 (QEMU status 1).
#       --exit: waits until QEMU exits by itself (e.g. ACPI poweroff);
#       returns 0 only for QEMU status 0.
#       --kill-at REGEX SECONDS: once REGEX matches a line of LOG, kills
#       QEMU with SIGKILL after SECONDS; returns 0 when it was killed that
#       way (a crash at a chosen point).
#       Except with --kill-at, a guest panic (its report's last line, "---[
#       end panic ]---") ends the boot at once with failure: a panicked
#       guest halts and never reaches a verdict or exits by itself.
#       With a host tuning knob set, boot first checks it (host_check, a
#       failure reported in LOG) and, once QEMU's vCPU threads exist, pins
#       and reports (host_tune) into LOG.host (a file of its own: the
#       serial output in LOG may be mid-line at that moment).
#       With R0_HOSTSTAT set (tools/bench.sh) boot adds a QMP socket,
#       writes QEMU's argument list to LOG.argv and runs
#       tools/benchstat.py watch beside QEMU, whose host counters land in
#       LOG.hoststat (its errors in LOG.hoststat.err).
#       QEMU and its wrapper have parent-death signals (setpriv
#       --pdeathsig): they end when the shell that ran boot dies, even by
#       SIGKILL.  boot's state directory is a mktemp -d in $TMPDIR (under
#       tools/verify.sh: the case's, removed with the case).
#       Log watching is incremental (log_events): one reader per boot
#       follows LOG (tail -F, inotify) into an awk matcher that tests each
#       new line once against the panic, verdict and --kill-at patterns and
#       reports a match as an event line on a FIFO, which boot reads with a
#       100 ms timeout (the timeout, the helper and QEMU's exit are the
#       O(1) checks between events).  The cost is O(new bytes) per boot
#       instead of O(log size) per 100 ms poll.  Several boots may run at
#       once in one shell (`boot ... &` per boot, distinct LOGs): all of
#       boot's state is local to its call.
#   kill_group PGID              terminate a process group (SIGTERM, then
#                                SIGKILL after 2 s)
#   wait_ready FILE TIMEOUT [PID]
#       waits for a line starting with "READY" in FILE (a helper's output,
#       tools/hostpeer.py ready); fails after TIMEOUT seconds or as soon as
#       process PID exits
#   wait_socket PATH TIMEOUT     waits for the UNIX socket PATH
#   start_vhost SOCKET CMD...    runs a vhost-user back-end listening on
#       SOCKET; prints "READY SOCKET" once the socket exists, then waits for
#       the back-end; fails when the socket does not appear within 5 s.
#       The back-end gets SIGTERM when start_vhost's shell dies (setpriv
#       --pdeathsig; Python or not).
#   helper_exit                  for tools/verify.sh cases: sets
#       HELPER_STATUS to the status helper() returned with and returns 0
#       once it returned, else empties it and returns 1 (non-blocking);
#       also in a subshell of the case (a concurrent boot), where a helper
#       that died without returning (a signal) reports 128
#   helper_wait                  for case check() / run(): waits (at most
#       120 s) until helper() returned and returns its status.  The
#       helper's process stays until the case's teardown while background
#       services helper() started still run (tools/verify.sh run_case), so
#       a case never `wait`s for $helper_pid itself.
#   kill_tree PID                SIGTERM to PID and all its descendants
#   virtio_clean LOG             no unexpected QEMU virtio core report
#
# Host tuning (SPEC 7.1, 27.1, 27.4), all opt-in and off by default:
#   HOST_MEM=hugetlb|prealloc|default   the guest RAM is a memfd memory
#       backend (`-machine memory-backend=`): hugetlb=on,hugetlbsize=2M
#       (host 2 MiB pages; host_check fails unless the 2 MiB pool's free
#       pages, /sys/kernel/mm/hugepages/hugepages-2048kB/free_hugepages,
#       cover MEM) or prealloc=on (every page faulted in before the guest
#       runs); default: QEMU's ordinary RAM
#   HOST_NODE=N                  binds that backend to host NUMA node N
#       (host-nodes=N,policy=bind)
#   PIN_CPUS=LIST                host CPUs (taskset -c syntax, e.g. 2-5,8):
#       QEMU runs with -name ring0,debug-threads=on and host_tune pins
#       vCPU i (thread "CPU i/KVM") to the (i mod n)-th CPU of the n in LIST
#       and IOThread j (thread "IO <id>", in thread order) to the
#       ((CPUS + j) mod n)-th, so a list longer than CPUS gives the
#       IOThreads CPUs of their own.  boot only (run.sh execs QEMU).
#   mem_backend ID SIZE [OPTS]   prints a memfd memory backend with OPTS and
#       the HOST_MEM / HOST_NODE options; cases that build the guest RAM
#       themselves (vhost_mem, the numa case) use it
#   host_check                   validates the knobs (message on stderr)
#   host_tune PGID               waits up to 60 s (a preallocation of
#       the RAM comes first) for QEMU's CPUS vCPU threads in process group
#       PGID, pins (PIN_CPUS) and prints
#         pin: <thread> tid <tid> cpu <c> current affinity list: <list>
#       (the list read back with taskset -p) and, for a memfd backend,
#         hostmem: <memfd name> size <kB> rss <kB> swap <kB> page <kB> policy <p>
#       per memfd mapping of QEMU (/proc/PID/smaps and numa_maps; the guest
#       RAM is memfd:memory-backend-memfd) and
#         hostmem-file: <memfd name> size <kB> allocated <kB>
#       per memfd QEMU holds open (stat of /proc/PID/fd/N: st_blocks counts
#       the file's pages whether resident or swapped out)
#
# Disk host I/O mode (SPEC 27.3): every file-backed disk the harness builds
# gets its host cache and AIO engine from disk_mode, chosen once per run:
#   cache=none (O_DIRECT, no host page-cache double caching; flushes still
#       reach the disk) when the disk directory's filesystem accepts an
#       O_DIRECT open and an aligned 4 KiB O_DIRECT write, else writeback;
#   aio=io_uring when this QEMU opens a file with it (probed once: a QEMU
#       built without liburing or a kernel with io_uring disabled refuses),
#       else aio=native when cache=none (Linux AIO needs O_DIRECT), else
#       threads.
#   R0_DISK_CACHE=none|writeback and R0_DISK_AIO=io_uring|native|threads
#   override the choice; any other value, aio=native without cache=none or
#   cache=none on a filesystem refusing O_DIRECT is an error.  Unsafe
#   cache modes (cache=unsafe, cache.no-flush) are never offered: they drop
#   the guest's flushes.
#   disk_mode DIR                sets and exports DISK_CACHE, DISK_AIO and
#       DISK_MODE ("cache=<c> aio=<a> (<reason>)"); returns 1 with a
#       message on stderr for an invalid override.  The probes cost one
#       small O_DIRECT write and one QEMU start (-machine none), done once
#       per process tree (exported results are reused).
#   disk_drive FILE ID [OPTS]    -drive of the raw FILE with id ID and the
#       extra drive options OPTS (e.g. discard=unmap)
#   disk_blockdev FILE NODE      -blockdev file node NODE of FILE (wrap it
#       in a raw node yourself)
#   Both record DISK_MODE in $W/disk.mode, which tools/verify.sh reports
#   once per case in its verdict.
#
# Device lists for the cases (one QEMU argument per line on stdout); W is
# the case's work directory:
#   vhost_mem                     shared memfd guest RAM for vhost-user
#   store_disk QUEUES             the blank 64 MiB store disk $W/store.img
#   blk_disks QUEUES              store disk + 16 MiB scratch disk "r0test"
#   device_list [--iommu]         every virtio device of the devices case;
#       --iommu: translated (iommu_platform=on), the store and r0test disks
#       added and the virtio-iommu left out
#   socket_net LISTEN_PORT QEMU_PORT [MAC]   virtio-net on a UDP socket
#       netdev: frames go to 127.0.0.1:LISTEN_PORT, QEMU receives on
#       QEMU_PORT
#   tap_net TAP [MAC]            virtio-net on the host TAP device TAP with
#       the vhost-net in-kernel datapath (vhost=on: QEMU fails when
#       /dev/vhost-net cannot be opened instead of falling back to its
#       userspace datapath)
#   tap_unusable                 prints why a TAP with vhost-net cannot be
#       used here (/dev/net/tun or /dev/vhost-net missing or not
#       read-write, no TAP creatable in an unprivileged user and network
#       namespace) and returns 0; returns 1 when it can

QEMU="${QEMU:-qemu-system-x86_64}"

qemu_base() {
  local image=$1 machine=${MACHINE:-q35,accel=kvm} own=1 a
  shift
  for a in "$@"; do [[ $a == *memdev=* ]] && own=0; done
  if (( own )) && { [[ ${HOST_MEM:-default} != default ]] || [[ -n ${HOST_NODE:-} ]]; }; then
    mem_backend hostmem "${MEM:-1G}"
    machine+=,memory-backend=hostmem
  fi
  printf '%s\n' -machine "$machine" -cpu "${CPU:-host}" -m "${MEM:-1G}" \
    -smp "${CPUS:-4}" -kernel "$image" -display none -serial stdio \
    -device isa-debug-exit,iobase=0xf4,iosize=0x04
  [[ ${REBOOT_OK:-0} == 1 ]] || printf '%s\n' -no-reboot
  [[ -z ${PIN_CPUS:-} ]] || printf '%s\n' -name ring0,debug-threads=on
}

mem_backend() {
  local opts=${3:+,$3}
  case ${HOST_MEM:-default} in
    hugetlb) opts+=,hugetlb=on,hugetlbsize=2M ;;
    prealloc) opts+=,prealloc=on ;;
  esac
  [[ -z ${HOST_NODE:-} ]] || opts+=",host-nodes=$HOST_NODE,policy=bind"
  printf '%s\n' -object "memory-backend-memfd,id=$1,size=$2$opts"
}

# MEM (QEMU size syntax: a number with an optional K, M, G or T suffix,
# default MiB) in MiB.
mem_mib() {
  local m=${MEM:-1G} n
  n=${m%[KkMmGgTt]}
  case ${m: -1} in
    [Kk]) echo $((n / 1024)) ;;
    [Gg]) echo $((n * 1024)) ;;
    [Tt]) echo $((n * 1024 * 1024)) ;;
    *) echo "$n" ;;
  esac
}

# A taskset -c list (e.g. 0-3,8) one CPU per line.
cpu_list() {
  local part a b
  local IFS=,
  for part in $1; do
    if [[ $part == *-* ]]; then
      a=${part%-*} b=${part#*-}
      seq "$a" "$b"
    else
      echo "$part"
    fi
  done
}

host_check() {
  case ${HOST_MEM:-default} in
    default | prealloc) ;;
    hugetlb)
      local pool=/sys/kernel/mm/hugepages/hugepages-2048kB free need
      free=$(cat "$pool/free_hugepages" 2>/dev/null || echo 0)
      need=$(( ($(mem_mib) + 1) / 2 ))
      if (( free < need )); then
        echo "host_check: HOST_MEM=hugetlb needs $need free 2 MiB pages for MEM=${MEM:-1G}, the host has $free (vm.nr_hugepages / $pool/nr_hugepages)" >&2
        return 1
      fi ;;
    *) echo "host_check: HOST_MEM=$HOST_MEM is not hugetlb, prealloc or default" >&2; return 1 ;;
  esac
  if [[ -n ${HOST_NODE:-} && ! -d /sys/devices/system/node/node${HOST_NODE} ]]; then
    echo "host_check: HOST_NODE=$HOST_NODE: no such host NUMA node" >&2
    return 1
  fi
  if [[ -n ${PIN_CPUS:-} ]]; then
    local c
    for c in $(cpu_list "$PIN_CPUS"); do
      if [[ ! $c =~ ^[0-9]+$ || ! -d /sys/devices/system/cpu/cpu$c ]]; then
        echo "host_check: PIN_CPUS=$PIN_CPUS: no host CPU '$c'" >&2
        return 1
      fi
    done
  fi
}

host_tune() {
  local pgid=$1 want=${CPUS:-4} start=$SECONDS pid='' p t comm vcpus=() ios=() j=0
  while :; do
    vcpus=() ios=()
    for p in $(pgrep -g "$pgid"); do
      for t in /proc/"$p"/task/*; do
        comm=$(cat "$t/comm" 2>/dev/null) || continue
        case $comm in
          CPU\ [0-9]*/KVM) pid=$p; vcpus+=("${t##*/}:$comm") ;;
          IO\ *) ios+=("${t##*/}:$comm") ;;
        esac
      done
    done
    (( ${#vcpus[@]} >= want )) && break
    if (( SECONDS - start >= 60 )); then
      echo "host_tune: ${#vcpus[@]} of $want vCPU threads after 60 s" >&2
      return 1
    fi
    sleep 0.05
  done
  if [[ -n ${PIN_CPUS:-} ]]; then
    local cpus i n e tid name cpu got
    mapfile -t cpus < <(cpu_list "$PIN_CPUS")
    n=${#cpus[@]}
    for e in "${vcpus[@]}" "${ios[@]}"; do
      tid=${e%%:*} name=${e#*:}
      if [[ $name == CPU\ * ]]; then
        i=${name#CPU }; i=${i%/KVM}
      else
        i=$((want + j)) j=$((j + 1))
      fi
      cpu=${cpus[i % n]}
      taskset -pc "$cpu" "$tid" > /dev/null || return 1
      got=$(taskset -pc "$tid") || return 1
      echo "pin: $name tid $tid cpu $cpu ${got#*\'s }"
    done
  fi
  if [[ ${HOST_MEM:-default} != default || -n ${HOST_NODE:-} ]]; then
    # One line per memfd mapping: start address, name, Size, Rss, Swap and
    # KernelPageSize from smaps; the policy from numa_maps by address.
    awk 'function flush() { if (m != "") print a, m, size, rss, swap, page; m = "" }
      /^[0-9a-f]+-[0-9a-f]+ / { flush(); if ($6 ~ /^\/memfd:/) { m = $6; split($1, r, "-"); a = r[1] }; next }
      m != "" && /^Size:/ { size = $2 }
      m != "" && /^Rss:/ { rss = $2 }
      m != "" && /^Swap:/ { swap = $2 }
      m != "" && /^KernelPageSize:/ { page = $2 }
      END { flush() }' "/proc/$pid/smaps" |
      while read -r addr name size rss swap page; do
        local policy
        policy=$(awk -v a="$addr" '$1 == a { print $2; exit }' "/proc/$pid/numa_maps")
        echo "hostmem: ${name#/} size $size rss $rss swap $swap page $page policy $policy"
      done
    local fd target
    for fd in /proc/"$pid"/fd/*; do
      target=$(readlink "$fd") || continue
      [[ $target == /memfd:* ]] || continue
      read -r size blocks <<< "$(stat -Lc '%s %b' "$fd")"
      echo "hostmem-file: ${target#/} size $((size / 1024)) allocated $((blocks / 2))"
    done
  fi
}

kill_group() {
  local pgid=$1 _
  kill -TERM -- "-$pgid" 2>/dev/null || return 0
  for _ in $(seq 20); do
    kill -0 -- "-$pgid" 2>/dev/null || return 0
    sleep 0.1
  done
  kill -KILL -- "-$pgid" 2>/dev/null || true
}

boot() {
  local mode=verdict regex='' delay=0
  case $1 in
    --exit) mode='exit'; shift ;;
    --kill-at) mode='kill'; regex=$2; delay=$3; shift 3 ;;
  esac
  local log=$1 timeout=$2 image=$3
  shift 3
  local args dir pgid tune=0
  mapfile -t args < <(qemu_base "$image" "$@")
  [[ -n ${BOOT_APPEND:-} ]] && args+=(-append "$BOOT_APPEND")
  : > "$log"
  if [[ ${HOST_MEM:-default} != default || -n ${HOST_NODE:-} || -n ${PIN_CPUS:-} ]]; then
    host_check 2>> "$log" || return 1
    tune=1
  fi
  # Under tools/verify.sh TMPDIR is the case's own directory, removed with
  # the case.
  dir=$(mktemp -d)
  if [[ -n ${R0_HOSTSTAT:-} ]]; then
    args+=(-qmp "unix:$dir/hoststat.qmp,server=on,wait=off")
    printf '%s\n' "$QEMU" "${args[@]}" "$@" > "$log.argv"
  fi
  # R0_PRF_DIR (build.sh pgo): the image is PGO-instrumented; at exit its
  # r0_prof_dump prints "PRF SECTION ..." and halts, and boot_wait copies
  # the counters through this QMP socket to R0_PRF_DIR/<log name>.cnts
  # (tools/pgo_profile.py fetch, which quits QEMU).
  [[ -n ${R0_PRF_DIR:-} ]] && args+=(-qmp "unix:$dir/prf.qmp,server=on,wait=off")
  [[ -n ${R0_BOLT_DIR:-} ]] && args+=(-qmp "unix:$dir/bolt.qmp,server=on,wait=on")
  # The wrapper runs in a new session (process group = its pid) and records
  # QEMU's exit status; setsid forks when called as a process group leader
  # (an interactive shell's job), so the group id comes from a file.
  # Parent-death signals chain both to the shell running boot: that shell
  # dying (even by SIGKILL, when no trap runs) ends the wrapper, and the
  # wrapper's end ends QEMU.  (setsid -w: a forked setsid stays as the
  # wrapper's parent instead of exiting at once, which would fire the
  # wrapper's parent-death signal.)
  setsid -w setpriv --pdeathsig TERM bash -c 'd=$1; shift; echo $$ > "$d/pgid"; setpriv --pdeathsig TERM "$@" < "${SERIAL_IN:-/dev/null}"; echo $? > "$d/status"' \
    _ "$dir" "$QEMU" "${args[@]}" "$@" >> "$log" 2>> "$log.qemu" &
  local start=$SECONDS
  until [[ -s $dir/pgid ]]; do
    if (( SECONDS - start >= 10 )); then
      echo "boot: QEMU wrapper did not start within 10 s" >> "$log"
      rm -rf "$dir"
      return 1
    fi
    sleep 0.05
  done
  pgid=$(<"$dir/pgid")
  local watch='' sampler='' rc evfd evpid
  if [[ -n ${R0_BOLT_DIR:-} ]]; then
    python3 tools/bolt_sample.py sample "$dir/bolt.qmp" "$log" "$R0_BOLT_DIR/${log##*/}.ips" 2> "$log.bolt" &
    sampler=$!
  fi
  mkfifo "$dir/events"
  # Read-write open: never blocks, and the FIFO stays open for the reader
  # while log_events' writer comes and goes.
  exec {evfd}<> "$dir/events"
  # (stderr: the reader's shell reports its pipeline's end as a job
  # status line, not output of the case.)
  log_events "$log" "$mode" "$regex" "$BASHPID" > "$dir/events" 2> /dev/null &
  evpid=$!
  # Not a job of this shell either (bash still reaps it).
  disown "$evpid"
  if [[ -n ${R0_HOSTSTAT:-} ]]; then
    python3 tools/benchstat.py watch "$pgid" "$dir/hoststat.qmp" "$log.hoststat" 2> "$log.hoststat.err" &
    watch=$!
  fi
  boot_wait
  rc=$?
  if [[ -n $sampler ]]; then
    wait "$sampler" || { cat "$log.bolt" >> "$log"; rc=1; }
  fi
  if [[ -n $watch ]]; then
    kill -TERM "$watch" 2>/dev/null
    wait "$watch"
  fi
  kill_tree "$evpid"
  exec {evfd}<&-
  rm -rf "$dir"
  return $rc
}

# log_events LOG MODE REGEX PID: boot's incremental log reader.  Follows
# LOG from its first byte (tail -F: inotify, so no polling; it also ends
# once process PID, the shell running boot, is gone) and prints, once each,
# "panic" for the guest's panic line (modes other than kill), "verdict" for
# the first TESTS PASSED / TESTS FAILED line (mode verdict), "prf" for an
# instrumented image's PGO counter hand-off line (PRF SECTION) and "kill"
# for the first line matching REGEX (mode kill; an ERE, passed through the
# environment so awk applies no escape processing).  Each line is matched
# once as it arrives: O(new bytes).
log_events() {
  tail -F -n +1 --pid="$4" "$1" 2>/dev/null |
    R0_KILL_RE=$3 LC_ALL=C awk -v mode="$2" '
      BEGIN { re = ENVIRON["R0_KILL_RE"] }
      mode != "kill" && $0 == "---[ end panic ]---" { print "panic"; fflush() }
      !p && /^PRF SECTION / { p = 1; print "prf"; fflush() }
      mode == "verdict" && !v && /^TESTS (PASSED|FAILED)/ { v = 1; print "verdict"; fflush() }
      mode == "kill" && !k && $0 ~ re { k = 1; print "kill"; fflush() }'
}

# The rest of boot, with boot's locals: pinning, then the wait for the end
# of QEMU in boot's mode.
boot_wait() {
  if (( tune )) && ! host_tune "$pgid" > "$log.host" 2>&1; then
    echo "boot: host_tune failed (see $log.host)" >> "$log"
    kill_group "$pgid"
    return 1
  fi
  local deadline=$((SECONDS + timeout)) killed=0 prf=0 status start ev
  while [[ ! -e $dir/status ]]; do
    if (( SECONDS >= deadline )); then
      echo "timeout after ${timeout}s" >> "$log"
      kill_group "$pgid"
      return 1
    fi
    # A case's helper (tools/verify.sh run_case) whose helper() failed while
    # QEMU runs has stopped driving the guest: end the boot now instead of
    # at the timeout.
    if [[ -n ${helper_pid:-} ]] && helper_exit && (( HELPER_STATUS != 0 )); then
      echo "boot: helper exited with status $HELPER_STATUS; QEMU stopped" >> "$log"
      kill_group "$pgid"
      return 1
    fi
    ev=
    read -r -t 0.1 -u "$evfd" ev
    case $ev in
      panic)
        echo "boot: guest panicked; QEMU stopped" >> "$log"
        kill_group "$pgid"
        return 1 ;;
      # The guest powers off through isa-debug-exit right after its verdict.
      verdict) deadline=$((SECONDS + 10)) ;;
      # An instrumented image hands its PGO counters over and halts.
      prf)
        if [[ -z ${R0_PRF_DIR:-} ]]; then
          echo "boot: PGO-instrumented image (PRF SECTION) without R0_PRF_DIR; QEMU stopped" >> "$log"
          kill_group "$pgid"
          return 1
        fi
        mkdir -p "$R0_PRF_DIR"
        if ! python3 tools/pgo_profile.py fetch "$dir/prf.qmp" "$log" \
            "$R0_PRF_DIR/$(basename "$log" .log).cnts" >> "$log.prf" 2>&1; then
          echo "boot: PGO counter fetch failed (see $log.prf); QEMU stopped" >> "$log"
          kill_group "$pgid"
          return 1
        fi
        prf=1 ;;
      kill)
        sleep "$delay"
        kill -KILL -- "-$pgid" 2>/dev/null
        echo "killed after ${delay}s" >> "$log"
        killed=1
        break ;;
    esac
  done
  if (( killed )); then
    start=$SECONDS
    while [[ ! -e $dir/status ]] && (( SECONDS - start < 10 )); do sleep 0.05; done
    return 0
  fi
  status=$(<"$dir/status")
  # After a counter fetch QEMU ended through QMP quit (status 0) instead of
  # isa-debug-exit: the verdict line alone decides.
  if (( prf )); then
    echo "qemu quit after the PGO counter fetch" >> "$log"
    [[ $mode == kill ]] && { echo "QEMU exited before '$regex'" >> "$log"; return 1; }
    [[ $mode == exit ]] && return 0
    grep -aqE -m1 '^TESTS PASSED' "$log"
    return
  fi
  case $mode in
    exit) echo "qemu exit status $status" >> "$log"; [[ $status == 0 ]] ;;
    kill) echo "QEMU exited before '$regex' (status $status)" >> "$log"; return 1 ;;
    # isa-debug-exit: QEMU exits with (value << 1) | 1, so guest 0 -> 1.
    *) grep -aqE -m1 '^TESTS PASSED' "$log" && [[ $status == 1 ]] ;;
  esac
}

wait_ready() {
  local file=$1 timeout=$2 pid=${3:-} start=$SECONDS
  until grep -aq '^READY' "$file" 2>/dev/null; do
    if (( SECONDS - start >= timeout )); then
      echo "wait_ready: no READY in $file within ${timeout}s" >&2
      return 1
    fi
    if [[ -n $pid ]] && ! kill -0 "$pid" 2>/dev/null; then
      echo "wait_ready: helper exited before READY ($file)" >&2
      return 1
    fi
    sleep 0.05
  done
}

wait_socket() {
  local path=$1 timeout=$2 start=$SECONDS
  until [[ -S $path ]]; do
    if (( SECONDS - start >= timeout )); then
      echo "wait_socket: $path did not appear within ${timeout}s" >&2
      return 1
    fi
    sleep 0.05
  done
}

start_vhost() {
  local sock=$1
  shift
  rm -f "$sock"
  setpriv --pdeathsig TERM "$@" &
  local pid=$!
  if ! wait_socket "$sock" 5; then
    kill_tree "$pid"
    return 1
  fi
  echo "READY $sock"
  wait "$pid"
}

helper_exit() {
  HELPER_STATUS=
  if [[ -s $TMPDIR/helper.status ]]; then
    HELPER_STATUS=$(<"$TMPDIR/helper.status")
  elif ! kill -0 "$helper_pid" 2>/dev/null; then
    # helper() writes the status file before its process ends: absent
    # now, it ended without returning.  Only the case's own shell can reap
    # it (a concurrent boot runs in a subshell).
    if [[ -s $TMPDIR/helper.status ]]; then
      HELPER_STATUS=$(<"$TMPDIR/helper.status")
    elif (( BASHPID == $$ )); then
      wait "$helper_pid"
      HELPER_STATUS=$?
    else
      HELPER_STATUS=128
    fi
  fi
  [[ -n $HELPER_STATUS ]]
}

helper_wait() {
  local start=$SECONDS
  until helper_exit; do
    if (( SECONDS - start >= 120 )); then
      echo "helper_wait: helper() still running after 120 s" >&2
      return 1
    fi
    sleep 0.05
  done
  return "$HELPER_STATUS"
}

kill_tree() {
  local pid=$1 child
  for child in $(pgrep -P "$pid"); do kill_tree "$child"; done
  kill -TERM "$pid" 2>/dev/null
}

# QEMU's virtio core reports guest protocol violations (e.g. a device
# reading a ring the guest already emptied) on stderr as "virtio: ...",
# which lands in LOG.qemu (boot).  The DMA tests aim a device at unmapped
# IOVAs on purpose, announcing each in LOG with "dma: expected device
# fault"; QEMU may report such a fault as a buffer it cannot map, so at
# most that many "bogus descriptor or out of resources" lines are expected
# and nothing else.  (The IOMMU models also print their own
# translation-fault messages, which are not virtio core reports.)  A log
# without LOG.qemu (a case that runs no QEMU) is clean.
virtio_clean() {
  local log=$1 expected found
  [[ -e $log.qemu ]] || return 0
  expected=$(grep -ac '^dma: expected device fault' "$log")
  found=$(grep -ac 'qemu-system-x86_64: virtio: bogus descriptor or out of resources' "$log.qemu")
  (( found <= expected )) &&
    ! grep -a 'qemu-system-x86_64: virtio: ' "$log.qemu" | grep -av 'bogus descriptor or out of resources'
}

vhost_mem() {
  mem_backend mem "${MEM:-1G}" share=on
  printf '%s\n' -numa node,memdev=mem
}

# The O_DIRECT probe of directory $1: open a new file with O_DIRECT and
# write one 4 KiB page from a page-aligned buffer (some filesystems accept
# the open and refuse the I/O); prints the refusal.
direct_probe() {
  python3 - "$1" <<'EOF'
import mmap, os, sys, tempfile
fd, path = tempfile.mkstemp(dir=sys.argv[1], prefix=".odirect-")
os.close(fd)
try:
    fd = os.open(path, os.O_WRONLY | os.O_DIRECT)
    try:
        os.write(fd, mmap.mmap(-1, 4096))
    finally:
        os.close(fd)
except OSError as e:
    print(e.strerror)
    sys.exit(1)
finally:
    os.unlink(path)
EOF
}

# Whether this QEMU opens a file in directory $1 with aio=io_uring and
# cache.direct=$2; prints QEMU's refusal.
uring_probe() {
  local f out st
  f=$(mktemp -p "$1" .uring-XXXXXX) || return 1
  truncate -s 4096 "$f"
  out=$(timeout 30 "$QEMU" -machine none -nodefaults -display none \
    -blockdev "driver=file,filename=$f,node-name=p,aio=io_uring,cache.direct=$2" -qmp stdio \
    <<< '{"execute":"qmp_capabilities"}{"execute":"quit"}' 2>&1)
  st=$?
  rm -f "$f"
  (( st == 0 )) || { grep -m1 "$QEMU:" <<< "$out" || echo "QEMU exit status $st"; return 1; }
}

disk_mode() {
  [[ -n ${DISK_MODE:-} ]] && return 0
  local dir=$1 fs refusal direct=1 cache aio why direct_opt=off
  case ${R0_DISK_CACHE:-} in
    '' | none | writeback) ;;
    *) echo "disk_mode: R0_DISK_CACHE=$R0_DISK_CACHE is not none or writeback" >&2; return 1 ;;
  esac
  case ${R0_DISK_AIO:-} in
    '' | io_uring | native | threads) ;;
    *) echo "disk_mode: R0_DISK_AIO=$R0_DISK_AIO is not io_uring, native or threads" >&2; return 1 ;;
  esac
  fs=$(stat -f -c %T "$dir") || return 1
  refusal=$(direct_probe "$dir") || direct=0
  if [[ -n ${R0_DISK_CACHE:-} ]]; then
    cache=$R0_DISK_CACHE why="R0_DISK_CACHE"
    if [[ $cache == none ]] && (( ! direct )); then
      echo "disk_mode: R0_DISK_CACHE=none but $dir ($fs) refuses O_DIRECT: $refusal" >&2
      return 1
    fi
  elif (( direct )); then
    cache=none why="O_DIRECT on $fs"
  else
    cache=writeback why="$fs refuses O_DIRECT: $refusal"
  fi
  [[ $cache == none ]] && direct_opt=on
  if [[ -n ${R0_DISK_AIO:-} ]]; then
    aio=$R0_DISK_AIO why+=", R0_DISK_AIO"
    if [[ $aio == native && $cache != none ]]; then
      echo "disk_mode: R0_DISK_AIO=native needs cache=none (Linux AIO is asynchronous only with O_DIRECT)" >&2
      return 1
    fi
    if [[ $aio == io_uring ]] && ! refusal=$(uring_probe "$dir" "$direct_opt"); then
      echo "disk_mode: R0_DISK_AIO=io_uring but this QEMU refuses it: $refusal" >&2
      return 1
    fi
  elif refusal=$(uring_probe "$dir" "$direct_opt"); then
    aio=io_uring why+=", io_uring accepted"
  elif [[ $cache == none ]]; then
    aio=native why+=", no io_uring: $refusal"
  else
    aio=threads why+=", no io_uring: $refusal"
  fi
  export DISK_CACHE=$cache DISK_AIO=$aio DISK_MODE="cache=$cache aio=$aio ($why)"
}

disk_drive() {
  disk_mode "$(dirname "$1")" || return 1
  [[ -z ${W:-} ]] || echo "$DISK_MODE" > "$W/disk.mode"
  printf '%s\n' -drive "file=$1,if=none,id=$2,format=raw,cache=$DISK_CACHE,aio=$DISK_AIO${3:+,$3}"
}

disk_blockdev() {
  disk_mode "$(dirname "$1")" || return 1
  [[ -z ${W:-} ]] || echo "$DISK_MODE" > "$W/disk.mode"
  local direct=off
  [[ $DISK_CACHE == none ]] && direct=on
  printf '%s\n' -blockdev "driver=file,filename=$1,node-name=$2,aio=$DISK_AIO,cache.direct=$direct"
}

store_disk() {
  rm -f "$W/store.img"; truncate -s 64M "$W/store.img"
  disk_drive "$W/store.img" d0
  printf '%s\n' -device "virtio-blk-pci,drive=d0,num-queues=${1:-1}"
}

blk_disks() {
  local queues=$1
  rm -f "$W/test.img"; truncate -s 16M "$W/test.img"
  store_disk "$queues"
  disk_drive "$W/test.img" d1 discard=unmap
  printf '%s\n' -device "virtio-blk-pci,drive=d1,serial=r0test,num-queues=$queues"
}

device_list() {
  local vio='' io='' viommu=(-device virtio-iommu-pci)
  if [[ ${1:-} == --iommu ]]; then
    vio=,iommu_platform=on,disable-legacy=on io=,iommu_platform=on viommu=()
    rm -f "$W/store.img" "$W/test.img"
    truncate -s 64M "$W/store.img"; truncate -s 16M "$W/test.img"
  fi
  printf '%s\n' -device "virtio-rng-pci$vio"
  if [[ -n $vio ]]; then
    disk_drive "$W/store.img" d0
    printf '%s\n' -device "virtio-blk-pci,drive=d0,num-queues=1$vio"
    disk_drive "$W/test.img" d1 discard=unmap
    printf '%s\n' -device "virtio-blk-pci,drive=d1,serial=r0test,num-queues=2$vio"
  fi
  printf '%s\n' -chardev "file,id=vc0,path=$W/vconsole.txt" -device "virtio-serial-pci$vio" \
    -device virtconsole,chardev=vc0,name=org.ring0.port0 \
    -chardev "socket,id=vs1,path=$W/vserial.sock,server=on,wait=off" \
    -device virtserialport,chardev=vs1,name=org.ring0.data \
    -device "virtio-balloon-pci,guest-stats-polling-interval=1$vio" \
    -device "virtio-rtc-pci$io" -device "virtio-scsi-pci,id=scsi0$vio" -device "virtio-gpu-pci$io" \
    -device "virtio-keyboard-pci$io" -device "virtio-tablet-pci$io" -device "virtio-nsm-pci$io" \
    "${viommu[@]}" -audiodev none,id=a0 -device "virtio-sound-pci,audiodev=a0$io" \
    -fsdev "local,id=f0,path=$W,security_model=none" \
    -device "virtio-9p-pci,fsdev=f0,mount_tag=tag0$vio"
}

tcp_bulk_peer() {
  python3 tools/tcp_peer.py bulk --seconds "$((timeout - 10))" \
    --ctrl "${PORT[ctrl]}" --sink "${PORT[sink]}" "$@"
}

socket_net() {
  printf '%s\n' -device "virtio-net-pci,netdev=n0,rss=on${3:+,mac=$3}" \
    -netdev "socket,id=n0,udp=127.0.0.1:$1,localaddr=127.0.0.1:$2"
}

tap_net() {
  printf '%s\n' -device "virtio-net-pci,netdev=n0${2:+,mac=$2}" \
    -netdev "tap,id=n0,ifname=$1,script=no,downscript=no,vhost=on"
}

tap_unusable() {
  local d err
  for d in /dev/net/tun /dev/vhost-net; do
    if [[ ! -c $d ]]; then
      echo "$d is missing (load the ${d##*/} module)"
      return 0
    fi
    if [[ ! -r $d || ! -w $d ]]; then
      echo "$d is not read-write for $(id -un) ($(stat -c '%A %U:%G' "$d"))"
      return 0
    fi
  done
  if ! err=$(unshare -rn ip tuntap add dev r0probe mode tap 2>&1); then
    echo "no TAP in an unprivileged user+network namespace (unshare -rn ip tuntap add: ${err:-failed})"
    return 0
  fi
  return 1
}
