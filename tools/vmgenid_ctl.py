#!/usr/bin/env python3
"""Host side of the verify `vmgenid` case (guest/test/crypto/rng_vm_test.mlir):
a real snapshot restore.

save SOCK LOG MIGFILE OUT
    Once the guest printed "rng: vm events wait", records the VM generation
    ID (query-vm-generation-id), saves the whole VM to MIGFILE (migrate to
    a file: the VM stops when the copy completes) and quits that QEMU.
resume SOCK LOG OUT
    The second QEMU, started with -incoming on MIGFILE and vmgenid
    guid=auto, gives the restored VM a new generation ID (QEMU
    docs/specs/vmgenid.rst) and resumes it, which marks every vCPU's pvclock
    PVCLOCK_GUEST_STOPPED (KVM_KVMCLOCK_CTRL).  Records the new ID, then
    stops the VM for 200 ms and resumes it once more, and returns at
    "rng: vm events done".
--check OUT     both IDs recorded and different.
Writes JSON records to OUT (merged across the two runs).
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import ready
from qmp import Qmp


def load(out):
    try:
        with open(out) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def store(out, rec):
    with open(out, "w") as f:
        json.dump(rec, f)


def save(sock, logpath, migfile, out):
    ready(sock)
    qmp = Qmp(sock, 30)
    rec = load(out)
    for line in qmp.follow_log(logpath):
        if line == "rng: vm events wait":
            rec["before"] = qmp.call("query-vm-generation-id")["guid"]
            qmp.call("migrate-set-capabilities",
                     capabilities=[{"capability": "events", "state": True}])
            qmp.call("migrate", uri=f"file:{migfile}")
            ev = qmp.wait_event("MIGRATION", 120, status="completed")
            rec["saved"] = ev is not None
            store(out, rec)
            qmp.call("quit")
            return


def resume(sock, logpath, out):
    ready(sock)
    qmp = Qmp(sock, 60)
    rec = load(out)
    # The incoming migration finished once the VM runs.
    deadline = time.monotonic() + 120
    while qmp.call("query-status")["status"] != "running":
        if time.monotonic() > deadline:
            raise RuntimeError("restored VM did not start")
        time.sleep(0.05)
    rec["after"] = qmp.call("query-vm-generation-id")["guid"]
    store(out, rec)
    qmp.call("stop")
    time.sleep(0.2)
    qmp.call("cont")
    for line in qmp.follow_log(logpath):
        if line == "rng: vm events done":
            break


def check(out):
    rec = load(out)
    if not rec.get("saved") or "after" not in rec or rec["before"] == rec["after"]:
        print(f"vmgenid: no restore with a new generation ID: {rec}")
        return 1
    return 0


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    cmd = sys.argv[1]
    if cmd == "--check":
        sys.exit(check(sys.argv[2]))
    elif cmd == "save":
        save(*sys.argv[2:6])
    elif cmd == "resume":
        resume(*sys.argv[2:5])
    else:
        sys.exit(f"usage: {__doc__}")
