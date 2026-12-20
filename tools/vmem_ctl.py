#!/usr/bin/env python3
"""Host side of the verify `memio` case (guest/test/virtio/mem_test.mlir).

The virtio-mem device only plugs up to its requested size (QEMU's
virtio_mem_state_change_request answers a PLUG that would take the plugged
size past requested_size with NACK), so a guest test can only make its
driver shrink when the host lowers requested_size.  This helper
follows the guest's serial log over QMP: on a line "vmem: test requested N"
it sets the device's requested-size property to N bytes (qom-set on the
device `vmem0dev`; QEMU updates the configuration space and raises a
configuration change interrupt).  The guest polls requested_size until it
reads N.  Runs until QEMU exits.
Usage: vmem_ctl.py SOCKET LOG
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import ready
from qmp import Qmp

PREFIX = "vmem: test requested "


def run(sock, logpath):
    ready(sock)
    qmp = Qmp(sock, 60)
    for line in qmp.follow_log(logpath):
        if line.startswith(PREFIX):
            size = int(line[len(PREFIX):])
            qmp.call("qom-set", path="/machine/peripheral/vmem0dev",
                     property="requested-size", value=size)
            print(f"vmem_ctl: requested-size {size}", flush=True)
    return 0


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(run(*sys.argv[1:3]))
