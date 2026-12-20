#!/usr/bin/env python3
"""Host side of the native PCIe hot-plug verify cases (guest io/pciehp.mlir).

unplug (guest/test/io/unplug_test.mlir): follows the guest's serial log.  On
"unplug: ready" it checks over QMP that the disk `unplug0` sits behind the
root port (query-pci) and issues device_del: QEMU presses the hot-plug
slot's attention button, and the guest answers by powering the slot off,
which completes the removal.  The helper then requires the DEVICE_DELETED
event for `unplug0` and its absence from query-pci, and waits for "unplug:
done".

hotplug (guest/test/io/hotplug_test.mlir): before the boot it writes the
disk image IMAGE (4 MiB, sector 8 holding the pattern byte i = 7i + 3) and
starts a UDP echo service on 127.0.0.1:ECHO_PORT (the guest reaches it as
its gateway on QEMU's user network and sends it datagrams through the IP
stack it attached to the hot-added virtio-net, once per binding).
On "hotplug: ready" it requires the hot-plug devices to be absent, then
device_adds them and requires each behind its port in query-pci (all
translated): a virtio-rng `hotrng` into the MSI root port `rp2`, a
virtio-blk `hot0` (serial r0hotplug, block node `hotdisk`) into the MSI-X
root port `rp1`, and into the MSI-X root ports `rp3` .. `rp8` a virtio-net
`hotnet` (user netdev `hn0`), a virtio-serial `hotser` with the
virtconsole `hotcon` ("org.ring0.hot" on the file chardev `hc0`) on its
bus, a virtio-scsi `hotscsi` with the scsi-hd `hotlun` (block node
`hotsd`, target 2: the generic SCSI tests, which run later in the case,
find no disk at target 0 and skip), a virtio-sound `hotsnd` (audiodev
`ha0`), a virtio-9p `hot9p` (fsdev `hp9`, mount tag hot9) and a
virtio-rtc `hotrtc`.  On "hotplug: remove" it issues device_del for the
eight (attention buttons: the guest powers the slots off after the 5 s
abort interval), requires DEVICE_DELETED for each and all gone from
query-pci, and requires the guest's pattern (byte i = 13i + 5) at sector
16 of IMAGE.  On "hotplug: removed" (the guest saw them go) it adds all
eight again and requires them in query-pci; then it waits for "hotplug:
done" and requires the console file CONSOLE to hold the guest's two
lines, one per binding, and the echo service to have echoed datagrams
before the removal and again after the re-add.

Each prints "hotplug_ctl: ok" when all of that happened.
Usage: hotplug_ctl.py unplug SOCKET LOG
       hotplug_ctl.py hotplug SOCKET LOG IMAGE CONSOLE ECHO_PORT
"""
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import listen, ready
from qmp import Qmp

SECTOR = 512
BLOCK = 4096


def find(devices, qdev):
    """The query-pci entry with qdev_id `qdev` (searching behind bridges)."""
    for d in devices:
        if d.get("qdev_id") == qdev:
            return d
        sub = d.get("pci_bridge", {}).get("devices", [])
        hit = find(sub, qdev)
        if hit:
            return hit
    return None


def pci_entry(qmp, qdev):
    for bus in qmp.call("query-pci"):
        hit = find(bus["devices"], qdev)
        if hit:
            return hit
    return None


def where(entry):
    return f"{entry['bus']:02x}:{entry['slot']:02x}.{entry['function']}"


def deleted(qmp, *qdevs):
    """device_del each of `qdevs` (their removals run at once), then
    DEVICE_DELETED for each within 30 s and none left in query-pci; an
    error line or None."""
    for qdev in qdevs:
        qmp.call("device_del", id=qdev)
    for qdev in qdevs:
        if qmp.wait_event("DEVICE_DELETED", 30, device=qdev) is None:
            return f"no DEVICE_DELETED for {qdev} within 30 s"
        if pci_entry(qmp, qdev) is not None:
            return f"query-pci still lists {qdev} after DEVICE_DELETED"
        print(f"hotplug_ctl: DEVICE_DELETED {qdev}, query-pci without it")
    return None


def unplug(sock, logpath):
    ready(sock)
    qmp = Qmp(sock, 30)
    removed = False
    for line in qmp.follow_log(logpath):
        if line == "unplug: ready":
            entry = pci_entry(qmp, "unplug0")
            if entry is None or entry["bus"] == 0:
                print(f"hotplug_ctl: unplug0 not behind a bridge: {entry}")
                return 1
            print(f"hotplug_ctl: unplug0 at {where(entry)}, device_del")
            err = deleted(qmp, "unplug0")
            if err:
                print(f"hotplug_ctl: {err}")
                return 1
            removed = True
        elif line == "unplug: done":
            if removed:
                print("hotplug_ctl: ok")
                return 0
            print("hotplug_ctl: guest done before the removal")
            return 1
    print("hotplug_ctl: QEMU exited before \"unplug: done\"")
    return 1


def pattern(mul, add):
    return bytes((i * mul + add) & 0xFF for i in range(BLOCK))


# The hot-plug devices, each translated (iommu_platform): qdev id, root
# port, device_add arguments, then the devices added on its bus.
LEGACY_OFF = {"disable-legacy": "on"}
HOT_DEVICES = (
    ("hotrng", "rp2", dict(driver="virtio-rng-pci", **LEGACY_OFF), ()),
    ("hot0", "rp1", dict(driver="virtio-blk-pci", drive="hotdisk",
                         serial="r0hotplug", **LEGACY_OFF), ()),
    ("hotnet", "rp3", dict(driver="virtio-net-pci", netdev="hn0",
                           **LEGACY_OFF), ()),
    ("hotser", "rp4", dict(driver="virtio-serial-pci", **LEGACY_OFF),
     (dict(driver="virtconsole", bus="hotser.0", id="hotcon", chardev="hc0",
           name="org.ring0.hot"),)),
    ("hotscsi", "rp5", dict(driver="virtio-scsi-pci", **LEGACY_OFF),
     (dict(driver="scsi-hd", bus="hotscsi.0", id="hotlun", drive="hotsd",
           **{"scsi-id": 2, "lun": 0}),)),
    ("hotsnd", "rp6", dict(driver="virtio-sound-pci", audiodev="ha0",
                           **LEGACY_OFF), ()),
    ("hot9p", "rp7", dict(driver="virtio-9p-pci", fsdev="hp9",
                          mount_tag="hot9", **LEGACY_OFF), ()),
    ("hotrtc", "rp8", dict(driver="virtio-rtc-pci"), ()),
)
HOT = tuple(q for q, _, _, _ in HOT_DEVICES)
CONSOLE_LINES = b"RING0 hot console 1\nRING0 hot console 2\n"


def add_all(qmp):
    """device_add every hot-plug device into its port (and its children on
    its bus), each required behind its port in query-pci; an error line or
    None."""
    for qdev, port, args, children in HOT_DEVICES:
        qmp.call("device_add", bus=port, id=qdev, iommu_platform=True, **args)
        for child in children:
            qmp.call("device_add", **child)
        entry = pci_entry(qmp, qdev)
        if entry is None or entry["bus"] == 0:
            return f"{qdev} not behind {port} after device_add: {entry}"
        print(f"hotplug_ctl: device_add {qdev} at {where(entry)}")
    return None


class Echo:
    """UDP echo service on 127.0.0.1:port in a daemon thread; `count` is
    the number of datagrams sent back so far."""

    def __init__(self, port):
        self.sock = listen("127.0.0.1", port, "udp")
        self.count = 0
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            data, peer = self.sock.recvfrom(65536)
            self.sock.sendto(data, peer)
            self.count += 1


def hotplug(sock, logpath, image, console, echo_port):
    with open(image, "wb") as f:
        f.truncate(4 << 20)
        f.seek(8 * SECTOR)
        f.write(pattern(7, 3))
    echo = Echo(int(echo_port))
    echoed = 0
    ready(sock)
    qmp = Qmp(sock, 30)
    stage = 0
    for line in qmp.follow_log(logpath):
        err = None
        if line == "hotplug: ready" and stage == 0:
            present = [q for q in HOT if pci_entry(qmp, q)]
            if present:
                err = f"present before the hot-add: {present}"
            else:
                err = add_all(qmp)
            stage = 1
        elif line == "hotplug: remove" and stage == 1:
            echoed = echo.count
            print(f"hotplug_ctl: udp echo {echoed} datagrams before the removal")
            err = deleted(qmp, *HOT)
            if err is None:
                with open(image, "rb") as f:
                    f.seek(16 * SECTOR)
                    if f.read(BLOCK) != pattern(13, 5):
                        err = "the guest's pattern is not at sector 16 of the image"
                    else:
                        print("hotplug_ctl: guest pattern at sector 16")
            stage = 2
        elif line == "hotplug: removed" and stage == 2:
            err = add_all(qmp)
            stage = 3
        elif line == "hotplug: done":
            after = echo.count - echoed
            if stage != 3:
                err = f"guest done at stage {stage}"
            elif not echoed:
                err = "no UDP echo from the hot-added NIC"
            elif not after:
                err = "no UDP echo from the re-added NIC"
            else:
                print(f"hotplug_ctl: udp echo {after} datagrams after the re-add")
                with open(console, "rb") as f:
                    got = f.read()
                if got != CONSOLE_LINES:
                    err = f"console file holds {got!r}"
                else:
                    print("hotplug_ctl: console lines of both bindings")
                    print("hotplug_ctl: ok")
                    return 0
        if err:
            print(f"hotplug_ctl: {err}")
            return 1
    print("hotplug_ctl: QEMU exited before \"hotplug: done\"")
    return 1


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "unplug" and len(sys.argv) == 4:
        sys.exit(unplug(*sys.argv[2:4]))
    if mode == "hotplug" and len(sys.argv) == 7:
        sys.exit(hotplug(*sys.argv[2:7]))
    print("\n".join(__doc__.strip().splitlines()[-2:]), file=sys.stderr)
    sys.exit(2)
