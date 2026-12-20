#!/usr/bin/env python3
"""Host side of the verify `balloon` case (guest/test/virtio/balloon_test.mlir).

Over QMP: sets the balloon target to 1000 MiB as soon as QEMU is up, then
follows the guest's serial log: "balloon: test inflate" -> 768 MiB,
"balloon: test deflate" -> records query-balloon, sets 1024 MiB, polls
query-balloon every 10 ms until the guest emptied the balloon (the final
value) and records the guest statistics (qom-get guest-stats), "balloon: test
hint" -> migrates the VM to a file
(precopy: the balloon device asks the guest for free page hints at the
start and sends STOP / DONE at the end), waits for MIGRATION completed and
resumes the source with `cont`.  Stops once "balloon: test done" and
"balloon: hint done" were both seen.  Every query runs while the guest
waits for the host (the deflation it settles on, the 3 s balloon=off
window): after a line the guest prints on its way out, QEMU may already
have exited (the case runs few tests after it).  Writes the records to OUT as JSON
and checks them with --check OUT.

--off (the `balloon-off` case, guest booted with balloon=off): sets the
target to 768 MiB and samples query-balloon's actual every 100 ms (a
thread) until the guest printed "balloon: off checked", which it does 3 s
after the target arrived; --check-off OUT requires at least 3 samples, all
the full 1 GiB (the guest never followed the target).
Usage: balloon_ctl.py SOCKET LOG OUT MIGFILE | --check OUT
       balloon_ctl.py --off SOCKET LOG OUT | --check-off OUT
"""
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import ready
from qmp import Qmp, QmpError

MIB = 1 << 20


def migrate(qmp, path):
    """Migrates to `path` and resumes the source; the final status.  QEMU
    emits MIGRATION events only with the `events` capability."""
    qmp.call("migrate-set-capabilities",
             capabilities=[{"capability": "events", "state": True}])
    qmp.call("migrate", uri=f"file:{path}")
    ev = qmp.wait_event("MIGRATION", 120, status="completed")
    status = qmp.call("query-migrate").get("status")
    if ev is not None:
        qmp.call("cont")
    return status


def run(sock, logpath, out, migfile):
    ready(sock)
    qmp = Qmp(sock, 30)
    qmp.call("balloon", value=1000 * MIB)
    rec = {}
    for line in qmp.follow_log(logpath):
        if line == "balloon: test inflate":
            qmp.call("balloon", value=768 * MIB)
        elif line == "balloon: test deflate":
            # The guest now waits until its balloon is empty again.
            rec["inflated"] = qmp.call("query-balloon")["actual"]
            qmp.call("balloon", value=1024 * MIB)
            rec["final"] = settle(qmp, 1024 * MIB, 30)
            # The guest still runs its remaining tests (statistics among
            # them, polled every second) after the balloon emptied.
            rec["stats"] = qmp.call("qom-get", path="/machine/peripheral/bal0",
                                    property="guest-stats")["stats"]
        elif line == "balloon: test done":
            rec["done"] = True
        elif line == "balloon: test hint":
            rec["migration"] = migrate(qmp, migfile)
        elif line.startswith("balloon: hint done"):
            rec["hint"] = line
        if "done" in rec and "hint" in rec:
            break
    with open(out, "w") as f:
        json.dump(rec, f)
    return 0


def settle(qmp, want, secs):
    """query-balloon's actual every 10 ms until it is `want` (at most secs
    seconds or until QEMU exits); the last value read."""
    end = time.monotonic() + secs
    actual = None
    while time.monotonic() < end:
        try:
            actual = qmp.call("query-balloon")["actual"]
        except QmpError:
            break
        if actual == want:
            break
        time.sleep(0.01)
    return actual


def run_off(sock, logpath, out):
    ready(sock)
    qmp = Qmp(sock, 30)
    qmp.call("balloon", value=768 * MIB)
    samples, stop = [], threading.Event()

    def sample():
        while not stop.is_set():
            try:
                samples.append(qmp.call("query-balloon")["actual"])
            except QmpError:
                return
            stop.wait(0.1)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    rec = {}
    for line in qmp.follow_log(logpath):
        if line == "balloon: off checked":
            break
    stop.set()
    sampler.join()
    rec["samples"] = len(samples)
    rec["actual"] = sorted(set(samples))
    with open(out, "w") as f:
        json.dump(rec, f)
    return 0


def check_off(out):
    with open(out) as f:
        rec = json.load(f)
    ok = rec.get("samples", 0) >= 3 and rec.get("actual") == [1024 * MIB]
    print(f"balloon_ctl: {rec} -> {'ok' if ok else 'BAD'}")
    return 0 if ok else 1


def check(out):
    with open(out) as f:
        rec = json.load(f)
    stats = rec["stats"]
    # AVAIL is free memory plus the reclaimable chunk cache.
    ok = (rec["inflated"] == 768 * MIB and rec["final"] == 1024 * MIB
          and 512 * MIB < stats["stat-total-memory"] <= 1024 * MIB
          and 0 < stats["stat-free-memory"] <= stats["stat-total-memory"]
          and stats["stat-free-memory"] <= stats["stat-available-memory"]
          <= stats["stat-total-memory"]
          and rec.get("migration") == "completed")
    print(f"balloon_ctl: {rec} -> {'ok' if ok else 'BAD'}")
    return 0 if ok else 1


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    if sys.argv[1] == "--check":
        sys.exit(check(sys.argv[2]))
    if sys.argv[1] == "--off":
        sys.exit(run_off(*sys.argv[2:5]))
    if sys.argv[1] == "--check-off":
        sys.exit(check_off(sys.argv[2]))
    sys.exit(run(*sys.argv[1:5]))
