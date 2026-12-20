#!/usr/bin/env python3
"""virtio-blk device (virtio 1.3 §5.2 "Block Device", device id 2) as a
vhost-user back-end for QEMU's generic
`vhost-user-test-device-pci,virtio-id=2,num_vqs=2,config_size=96`: a
host-managed zoned disk (VIRTIO_BLK_F_ZONED, §5.2.6.3) with SECURE_ERASE
and GET_LIFETIME on a file backing.  QEMU's built-in virtio-blk offers none
of these without a host zoned device, and its vhost-user-blk-pci masks the
feature bits it does not know.

Offered: SIZE_MAX (1), SEG_MAX (2), GEOMETRY (4), BLK_SIZE (6), FLUSH (9),
TOPOLOGY (10), MQ (12), LIFETIME (15), SECURE_ERASE (16), ZONED (17).
Configuration (struct virtio_blk_config, 96 bytes, little endian):
capacity 131072 sectors (64 MiB), size_max 4096, seg_max 8, geometry
128/16/64, blk_size 512, physical_block_exp 3 (4 KiB), alignment_offset 0,
min_io_size 8 and opt_io_size 128 logical blocks, num_queues 2,
max_secure_erase_sectors 64, max_secure_erase_seg 1,
secure_erase_sector_alignment 8, zoned {zone_sectors 2048 (1 MiB),
max_open_zones 2, max_active_zones 3, max_append_sectors 64,
write_granularity 512, model 1 (host-managed)}.

Zones: 64 of 2048 sectors; zones 0-3 conventional (NOT_WP), the rest
sequential-write-required.  The state machine follows virtio 1.3 §5.2.6.3
and ZBC: a write or append to an EMPTY or CLOSED zone opens it implicitly
(an implicitly open zone is closed to make room when max_open_zones are
open; ZONE_OPEN_RESOURCE when all are explicitly open; an EMPTY zone needs
an active slot, ZONE_ACTIVE_RESOURCE beyond max_active_zones); a write
must start at the write pointer (ZONE_UNALIGNED_WP), stay in its zone and
not hit a FULL zone (ZONE_INVALID_CMD); the zone is FULL when the write
pointer reaches its end.  ZONE_OPEN/CLOSE/FINISH/RESET take a zone start
sector (ZONE_INVALID_CMD otherwise or on a conventional zone); RESET zeroes
the zone, RESET_ALL resets every sequential zone.  ZONE_APPEND writes at
the write pointer, at most max_append_sectors, and returns the written
sector in front of the status byte.  ZONE_REPORT fills
struct virtio_blk_zone_report (64-byte header, 64-byte descriptors) from
the zone holding the request sector on.

Device checks: a data segment longer than size_max, more data segments
than seg_max, a length not a multiple of 512 or a range past the capacity
fail with IOERR; SECURE_ERASE takes at most max_secure_erase_seg segments
of at most max_secure_erase_sectors each with flags 0 (UNSUPP otherwise)
and zeroes them.  GET_LIFETIME answers pre_eol_info 1 (normal),
device_lifetime_est_typ_a 3, typ_b 2.  GET_ID answers "r0zoned".  Types not
offered (DISCARD, WRITE_ZEROES, unknown) answer UNSUPP.

Ordering: each kick drains every available chain of the queue and
processes the batch last-first; a device may complete requests in any
order (§2.7.13), so a driver that keeps two writes to one sequential zone
in flight sees ZONE_UNALIGNED_WP.  The two request queues are served by
their own worker threads (vhost_user.py) in parallel: zone state and the
counters are under the device lock (a write's zone check and write
pointer move are one step, the data transfer runs outside it), reads,
conventional-zone and appended data, FLUSH and SECURE_ERASE run unlocked.

Log lines (stdout, "blk_backend: ..."):
  req <TYPE> q=<q> sector=<s> sectors=<n> segs=<k> status=<STATUS>
      [lba=<sector>] [zones=<n>]  one per request
  batch q=<q> n=<k>                    a kick that found k > 1 chains
  summary requests=<n> <TYPE>=<n>... errors=<n>

Costs: a request is O(its bytes + segments); a zone report O(zones
reported); a reset O(zone size).

usage: blk_backend.py SOCKET IMAGE
"""

import collections
import os
import struct
import sys

import vhost_user as vu

F_SIZE_MAX, F_SEG_MAX, F_GEOMETRY, F_BLK_SIZE, F_FLUSH = 1, 2, 4, 6, 9
F_TOPOLOGY, F_MQ, F_LIFETIME, F_SECURE_ERASE, F_ZONED = 10, 12, 15, 16, 17

T_IN, T_OUT, T_FLUSH, T_GET_ID, T_GET_LIFETIME = 0, 1, 4, 8, 10
T_SECURE_ERASE, T_ZONE_APPEND, T_ZONE_REPORT = 14, 15, 16
T_ZONE_OPEN, T_ZONE_CLOSE, T_ZONE_FINISH, T_ZONE_RESET, T_ZONE_RESET_ALL = 18, 20, 22, 24, 26
ZONE_MGMT = (T_ZONE_REPORT, T_ZONE_OPEN, T_ZONE_CLOSE, T_ZONE_FINISH, T_ZONE_RESET, T_ZONE_RESET_ALL)
TYPES = {T_IN: "IN", T_OUT: "OUT", T_FLUSH: "FLUSH", T_GET_ID: "GET_ID",
         T_GET_LIFETIME: "GET_LIFETIME", 11: "DISCARD", 13: "WRITE_ZEROES",
         T_SECURE_ERASE: "SECURE_ERASE", T_ZONE_APPEND: "ZONE_APPEND",
         T_ZONE_REPORT: "ZONE_REPORT", T_ZONE_OPEN: "ZONE_OPEN",
         T_ZONE_CLOSE: "ZONE_CLOSE", T_ZONE_FINISH: "ZONE_FINISH",
         T_ZONE_RESET: "ZONE_RESET", T_ZONE_RESET_ALL: "ZONE_RESET_ALL"}

S_OK, S_IOERR, S_UNSUPP = 0, 1, 2
S_ZONE_INVALID_CMD, S_ZONE_UNALIGNED_WP = 3, 4
S_ZONE_OPEN_RESOURCE, S_ZONE_ACTIVE_RESOURCE = 5, 6
STATUS = ["OK", "IOERR", "UNSUPP", "ZONE_INVALID_CMD", "ZONE_UNALIGNED_WP",
          "ZONE_OPEN_RESOURCE", "ZONE_ACTIVE_RESOURCE"]

Z_CONV, Z_SWR = 1, 2
ZS_NOT_WP, ZS_EMPTY, ZS_IOPEN, ZS_EOPEN, ZS_CLOSED, ZS_FULL = 0, 1, 2, 3, 4, 14

SECTOR = 512
CAPACITY = 131072
SIZE_MAX = 4096
SEG_MAX = 8
ZONE_SECTORS = 2048
NZONES = CAPACITY // ZONE_SECTORS
NCONV = 4
MAX_OPEN = 2
MAX_ACTIVE = 3
MAX_APPEND = 64
SE_MAX_SECTORS = 64
SE_MAX_SEG = 1
SE_ALIGN = 8
SERIAL = b"r0zoned"


def log(msg):
    print(f"blk_backend: {msg}\n", end="", flush=True)  # one write per line: threads log too


class DeviceError(Exception):
    def __init__(self, status):
        super().__init__(STATUS[status])
        self.status = status


class Zone:
    def __init__(self, index):
        self.start = index * ZONE_SECTORS
        self.end = self.start + ZONE_SECTORS
        self.type = Z_CONV if index < NCONV else Z_SWR
        self.state = ZS_NOT_WP if self.type == Z_CONV else ZS_EMPTY
        self.wp = self.end if self.type == Z_CONV else self.start


class ZonedDisk(vu.Device):
    features = (1 << F_SIZE_MAX | 1 << F_SEG_MAX | 1 << F_GEOMETRY | 1 << F_BLK_SIZE
                | 1 << F_FLUSH | 1 << F_TOPOLOGY | 1 << F_MQ | 1 << F_LIFETIME
                | 1 << F_SECURE_ERASE | 1 << F_ZONED)
    protocol_features = 1 << vu.PROTO_CONFIG
    num_queues = 2

    def __init__(self, image):
        self.fd = os.open(image, os.O_RDWR)
        if os.fstat(self.fd).st_size < CAPACITY * SECTOR:
            os.ftruncate(self.fd, CAPACITY * SECTOR)
        self.counts = collections.Counter()
        self.errors = 0
        self.requests = 0
        self.init_zones()

    def init_zones(self):
        self.zones = [Zone(i) for i in range(NZONES)]

    def config(self):
        return struct.pack(
            "<QIIHBBIBBHIBBHIIIIIB3xIIIIIIIIB3x",
            CAPACITY, SIZE_MAX, SEG_MAX,
            128, 16, 64,                          # geometry
            SECTOR,                               # blk_size
            3, 0, 8, 128,                         # topology
            0, 0, 2,                              # writeback, unused0, num_queues
            0, 0, 0, 0, 0, 0,                     # discard / write zeroes
            SE_MAX_SECTORS, SE_MAX_SEG, SE_ALIGN,
            ZONE_SECTORS, MAX_OPEN, MAX_ACTIVE, MAX_APPEND, SECTOR, 1)

    def reset(self):
        log("device reset")
        with self.lock:
            self.init_zones()

    # ---- virtqueues ----

    def kick(self, q):
        batch = []
        while (chain := q.pop()) is not None:
            batch.append(chain)
        if len(batch) > 1:
            log(f"batch q={q.index} n={len(batch)}")
        done = [(chain, self.request(q.index, chain)) for chain in reversed(batch)]
        if done:
            old = q.used_idx
            q.push_many(done)
            q.notify(old)

    # ---- zones ----

    def zone(self, sector):
        return self.zones[sector // ZONE_SECTORS]

    def counts_open_active(self):
        opened = sum(1 for z in self.zones if z.state in (ZS_IOPEN, ZS_EOPEN))
        active = opened + sum(1 for z in self.zones if z.state == ZS_CLOSED)
        return opened, active

    def open_zone(self, z, explicit):
        """Moves z to an open state, enforcing the resource limits."""
        if z.state in (ZS_IOPEN, ZS_EOPEN):
            if explicit:
                z.state = ZS_EOPEN
            return
        opened, active = self.counts_open_active()
        if z.state == ZS_EMPTY and active >= MAX_ACTIVE:
            raise DeviceError(S_ZONE_ACTIVE_RESOURCE)
        if opened >= MAX_OPEN:
            victim = next((v for v in self.zones if v.state == ZS_IOPEN), None)
            if victim is None:
                raise DeviceError(S_ZONE_OPEN_RESOURCE)
            victim.state = ZS_CLOSED
        z.state = ZS_EOPEN if explicit else ZS_IOPEN

    def write_zone(self, sector, n):
        """Zone checks of a write of n sectors at sector; returns its zone."""
        z = self.zone(sector)
        if sector + n > z.end:
            raise DeviceError(S_ZONE_INVALID_CMD)
        if z.type == Z_CONV:
            return z
        if z.state == ZS_FULL:
            raise DeviceError(S_ZONE_INVALID_CMD)
        if sector != z.wp:
            raise DeviceError(S_ZONE_UNALIGNED_WP)
        self.open_zone(z, False)
        return z

    def advance(self, z, n):
        if z.type == Z_SWR:
            z.wp += n
            if z.wp == z.end:
                z.state = ZS_FULL

    def zero(self, sector, n):
        os.pwrite(self.fd, bytes(n * SECTOR), sector * SECTOR)

    def mgmt_zone(self, sector):
        if sector % ZONE_SECTORS or sector >= CAPACITY:
            raise DeviceError(S_ZONE_INVALID_CMD)
        z = self.zone(sector)
        if z.type == Z_CONV:
            raise DeviceError(S_ZONE_INVALID_CMD)
        return z

    def reset_zone(self, z):
        if z.wp != z.start:
            self.zero(z.start, z.wp - z.start)
        z.state = ZS_EMPTY
        z.wp = z.start

    # ---- requests ----

    @staticmethod
    def finish(chain, status, data=b""):
        """Device-written part: data from offset 0, status as the last byte."""
        room = chain.write_len
        if room < 1:
            raise vu.ProtocolError("request without a status byte")
        chain.write(data[:room - 1])
        chain.write(bytes([status]), room - 1)
        return min(len(data), room - 1) + 1

    def check_data(self, segs, sector):
        total = sum(len(s) for s in segs)
        if len(segs) > SEG_MAX or any(len(s) > SIZE_MAX for s in segs):
            raise DeviceError(S_IOERR)
        if total % SECTOR or sector + total // SECTOR > CAPACITY:
            raise DeviceError(S_IOERR)
        return total // SECTOR

    def request(self, qi, chain):
        out = chain.readable
        hdr = bytes(out[0]) if out else b""
        if len(hdr) < 16:
            raise vu.ProtocolError("request header shorter than 16 bytes")
        rtype, _, sector = struct.unpack_from("<IIQ", hdr)
        name = TYPES.get(rtype, f"T{rtype}")
        n = 0
        segs = 0
        extra = ""
        reply = b""
        try:
            if rtype == T_IN:
                ins = chain.writable
                data_segs = []
                left = chain.write_len - 1
                for s in ins:
                    if left <= 0:
                        break
                    data_segs.append(s[:min(len(s), left)])
                    left -= len(s)
                segs = len(data_segs)
                n = self.check_data(data_segs, sector)
                reply = os.pread(self.fd, n * SECTOR, sector * SECTOR)
            elif rtype in (T_OUT, T_ZONE_APPEND):
                data_segs = out[1:]
                segs = len(data_segs)
                n = self.check_data(data_segs, sector)
                # The zone checks and the write pointer move are one step
                # under the zone lock (the write reserves its sectors, so
                # concurrent appends get distinct LBAs); the data write
                # runs outside it, in parallel with the other ring.
                with self.lock:
                    if rtype == T_ZONE_APPEND:
                        if sector % ZONE_SECTORS or n > MAX_APPEND or n == 0:
                            raise DeviceError(S_ZONE_INVALID_CMD)
                        z = self.zone(sector)
                        if z.type == Z_CONV:
                            raise DeviceError(S_ZONE_INVALID_CMD)
                        at = z.wp
                        z = self.write_zone(at, n)
                    else:
                        at = sector
                        z = self.write_zone(at, n)
                    self.advance(z, n)
                os.pwrite(self.fd, b"".join(bytes(s) for s in data_segs), at * SECTOR)
                if rtype == T_ZONE_APPEND:
                    reply = struct.pack("<Q", at)
                    extra = f" lba={at}"
            elif rtype == T_FLUSH:
                os.fsync(self.fd)
            elif rtype == T_GET_ID:
                reply = SERIAL.ljust(20, b"\0")
            elif rtype == T_GET_LIFETIME:
                reply = struct.pack("<HHH", 1, 3, 2)
            elif rtype == T_SECURE_ERASE:
                body = b"".join(bytes(s) for s in out[1:])
                if len(body) % 16 or not body:
                    raise DeviceError(S_IOERR)
                ranges = [struct.unpack_from("<QII", body, o) for o in range(0, len(body), 16)]
                segs = len(ranges)
                if segs > SE_MAX_SEG:
                    raise DeviceError(S_IOERR)
                for s, cnt, flags in ranges:
                    if flags or cnt > SE_MAX_SECTORS:
                        raise DeviceError(S_UNSUPP)
                    if s + cnt > CAPACITY:
                        raise DeviceError(S_IOERR)
                sector, n = ranges[0][0], ranges[0][1]
                for s, cnt, _ in ranges:
                    self.zero(s, cnt)
            elif rtype in ZONE_MGMT:
                with self.lock:
                    reply, extra = self.zone_mgmt(rtype, sector, chain)
            else:
                raise DeviceError(S_UNSUPP)
            status = S_OK
        except DeviceError as e:
            status = e.status
            reply = b""
            extra = ""
        with self.lock:
            self.requests += 1
            self.counts[name] += 1
            if status != S_OK:
                self.errors += 1
        log(f"req {name} q={qi} sector={sector} sectors={n} segs={segs} "
            f"status={STATUS[status]}{extra}")
        return self.finish(chain, status, reply)

    def zone_mgmt(self, rtype, sector, chain):
        """Zone report and management commands (caller holds the zone
        lock); returns (reply, log suffix)."""
        if rtype == T_ZONE_REPORT:
            if sector >= CAPACITY:
                raise DeviceError(S_IOERR)
            room = (chain.write_len - 1 - 64) // 64
            if room < 0:
                raise DeviceError(S_IOERR)
            first = sector // ZONE_SECTORS
            picked = self.zones[first:first + room]
            reply = struct.pack("<Q56x", len(picked)) + b"".join(
                struct.pack("<QQQBB38x", ZONE_SECTORS, z.start, z.wp, z.type, z.state)
                for z in picked)
            return reply, f" zones={len(picked)}"
        if rtype == T_ZONE_OPEN:
            z = self.mgmt_zone(sector)
            if z.state == ZS_FULL:
                raise DeviceError(S_ZONE_INVALID_CMD)
            self.open_zone(z, True)
        elif rtype == T_ZONE_CLOSE:
            z = self.mgmt_zone(sector)
            if z.state == ZS_FULL:
                raise DeviceError(S_ZONE_INVALID_CMD)
            if z.state in (ZS_IOPEN, ZS_EOPEN):
                z.state = ZS_EMPTY if z.wp == z.start else ZS_CLOSED
        elif rtype == T_ZONE_FINISH:
            z = self.mgmt_zone(sector)
            z.state = ZS_FULL
            z.wp = z.end
        elif rtype == T_ZONE_RESET:
            self.reset_zone(self.mgmt_zone(sector))
        else:
            for z in self.zones:
                if z.type == Z_SWR and z.state != ZS_EMPTY:
                    self.reset_zone(z)
        return b"", ""

    def summary(self):
        per = " ".join(f"{k}={v}" for k, v in sorted(self.counts.items()))
        log(f"summary requests={self.requests} {per} errors={self.errors}")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__.rsplit("usage: ", 1)[1])
    dev = ZonedDisk(sys.argv[2])
    try:
        vu.serve(dev, sys.argv[1])
    finally:
        dev.summary()


if __name__ == "__main__":
    main()
