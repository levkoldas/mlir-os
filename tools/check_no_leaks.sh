#!/usr/bin/env bash
# Process-leak check and teardown of a harness run (tools/verify.sh).
#
#   tools/check_no_leaks.sh [--kill] NAME=VALUE
#
# Design: tools/verify.sh exports R0_VERIFY_RUN=<run id> for its whole run
# and R0_VERIFY_CASE=<run id>/<case> for each case process; every process
# a case starts (its subshells, helpers, QEMU and its setsid wrapper,
# whatever those start in turn) inherits the variable, whatever process
# group, session or parent it ends up in: a process orphaned and
# reparented keeps its environment.  /proc/PID/environ is the environment
# a process was exec'd with (a forked subshell shares its parent's), so
# the tag is the run's membership record, independent of the process tree.
#
# Lists every live process whose environment holds NAME=VALUE, except this
# script and its ancestors (a case tearing down its own tree carries the
# tag itself), as
#   leak: pid <pid> ppid <ppid> age <seconds>s: <command line>
# and exits 1 when there is any, 0 when there is none.
#   --kill   first terminates them: SIGTERM, up to 5 s for them to exit,
#            then SIGKILL and up to 5 s more; repeated while new members
#            appear (a process forking during the teardown), at most 5
#            rounds; then lists the survivors as above.
# Zombies are not members (their environ reads empty): their parent or
# init reaps them.  Cost: one scan reads every /proc/PID/environ readable
# by this user, O(processes on the host), about 10 ms; no child process
# runs during a scan (one would carry the tag too).
set -uo pipefail
exec python3 - "$@" <<'EOF'
import os
import signal
import sys
import time

args = sys.argv[1:]
kill = bool(args) and args[0] == "--kill"
if kill:
    args = args[1:]
if len(args) != 1 or "=" not in args[0] or args[0].startswith("="):
    sys.exit("usage: tools/check_no_leaks.sh [--kill] NAME=VALUE")
tag = args[0].encode()


def stat_fields(pid):
    with open("/proc/%d/stat" % pid) as f:
        return f.read().rsplit(")", 1)[1].split()


keep = set()
pid = os.getpid()
while pid > 1 and pid not in keep:
    keep.add(pid)
    try:
        pid = int(stat_fields(pid)[1])
    except OSError:
        break


def members():
    found = []
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) in keep:
            continue
        try:
            with open("/proc/%s/environ" % d, "rb") as f:
                env = f.read()
        except OSError:
            continue
        if tag in env.split(b"\0"):
            found.append(int(d))
    return found


def describe(pid):
    try:
        fields = stat_fields(pid)
        with open("/proc/%d/cmdline" % pid, "rb") as f:
            cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
        with open("/proc/uptime") as f:
            up = float(f.read().split()[0])
    except OSError:
        return None
    age = up - int(fields[19]) / os.sysconf("SC_CLK_TCK")
    if len(cmd) > 300:
        cmd = cmd[:300] + "..."
    return "leak: pid %d ppid %s age %ds: %s" % (pid, fields[1], age, cmd)


def signal_all(pids, sig, grace):
    for p in pids:
        try:
            os.kill(p, sig)
        except ProcessLookupError:
            pass
    end = time.monotonic() + grace
    left = set(pids)
    while left and time.monotonic() < end:
        time.sleep(0.05)
        left &= set(members())
    return left


if kill:
    for _ in range(5):
        pids = members()
        if not pids:
            break
        left = signal_all(pids, signal.SIGTERM, 5.0)
        if left:
            signal_all(left, signal.SIGKILL, 5.0)

lines = [l for l in map(describe, members()) if l]
for l in lines:
    print(l)
sys.exit(1 if lines else 0)
EOF
