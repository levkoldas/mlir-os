#!/usr/bin/env python3
"""virtio-fs device (virtio 1.2 §5.11, device id 26) as a vhost-user
back-end for QEMU's generic `vhost-user-test-device-pci,virtio-id=26,
num_vqs=3,config_size=44`: a FUSE server (protocol 7.38, linux/fuse.h)
exporting one host directory, with the notification queue and the DAX
cache window that QEMU's vhost-user-fs-pci / virtiofsd path does not offer.

Configuration (§5.11.4): tag "r0fs" (or --tag), num_request_queues 1,
notify_buf_size 512.  Queues: 0 hiprio, 1 notification queue when the
driver acked VIRTIO_FS_F_NOTIFICATION (bit 0, §5.11.3), else the request
queue, 2 the request queue with notifications.

DAX window (§5.11.5, VIRTIO_FS_SHMCAP_ID_CACHE = shared memory region 0):
--dax-window BYTES asks the front-end for region 0 (vhost-user
VHOST_USER_PROTOCOL_F_SHMEM, GET_SHMEM_CONFIG; vhost-user-test-device-pci
exposes it as a VIRTIO_PCI_CAP_SHARED_MEMORY_CFG capability on BAR 4).
FUSE_INIT then answers FUSE_MAP_ALIGNMENT with map_alignment 12 (4 KiB).
FUSE_SETUPMAPPING (48) opens the node's file and hands it to the front-end
with BACKEND_SHMEM_MAP at the requested window offset; a mapping
overlapping existing ones replaces them (each removed whole, as the
front-end only unmaps whole mappings).  FUSE_REMOVEMAPPING (49) unmaps
each listed range, which must be one whole mapping (-EINVAL otherwise).
QEMU 11.1's front-end maps through memory_region_init_ram_from_fd: the
range must lie inside the file (it checks the file size; -EINVAL here for
a range past end of file, where virtiofsd would map and fault on access)
and the mapping is MAP_SHARED writable even without the RW flag (RAM_SHARED
| RAM_READONLY_FD without RAM_READONLY), so the fd passed is always
read-write; FUSE_SETUPMAPPING_FLAG_WRITE still needs a writable fh and sets
the RW flag.

Operations: INIT 26, DESTROY 38, LOOKUP 1, FORGET 2 / BATCH_FORGET 42
(no reply; hiprio or request queue), GETATTR 3, OPEN 14, READ 15, WRITE 16,
FLUSH 25, RELEASE 18, OPENDIR 27, READDIR 28, RELEASEDIR 29, SETUPMAPPING,
REMOVEMAPPING; anything else -ENOSYS.  Node ids are assigned per host inode
(st_dev, st_ino) and live until FORGET drops their lookup count to 0; the
root is node 1.

Notifications (§5.11.6.4; FUSE notify messages: fuse_out_header with
unique 0 and error = the notify code): every 50 ms the server stats the
path of every node with lookups and sends
  FUSE_NOTIFY_DELETE (6)       {parent, child, namelen} name  the name is gone
  FUSE_NOTIFY_INVAL_ENTRY (3)  {parent, namelen, flags} name  the name now
                               names another inode
  FUSE_NOTIFY_INVAL_INODE (2)  {ino, off 0, len -1}           size, mtime or
                               ctime changed (this server's own WRITE
                               refreshes the snapshot first)
With notifications the entry and attribute validity is 3600 s (freshness
comes from the notifications), without them 1 s.  Notifications wait in
a queue (64) for posted buffers; one larger than its buffer is dropped.

Every request, mapping and notification is logged on stdout
("fs_backend: ..."); the final summary line counts requests per opcode,
notifications delivered and dropped, and the mappings left.

Costs: a request is O(arguments + reply); the change scan is O(nodes)
stat calls per 50 ms.

usage: fs_backend.py SOCKET DIR [--tag TAG] [--dax-window BYTES]
"""

import argparse
import collections
import errno
import os
import struct
import time

import vhost_user as vu

FS_F_NOTIFICATION = 0
SHMCAP_ID_CACHE = 0
NOTIFY_BUF_SIZE = 512
MAX_WRITE = 65536
MAP_ALIGNMENT = 12
PENDING_MAX = 64
SCAN = 0.05

LOOKUP, FORGET, GETATTR, OPEN, READ, WRITE, RELEASE = 1, 2, 3, 14, 15, 16, 18
FLUSH, INIT, OPENDIR, READDIR, RELEASEDIR, DESTROY = 25, 26, 27, 28, 29, 38
BATCH_FORGET, SETUPMAPPING, REMOVEMAPPING = 42, 48, 49
NAMES = {LOOKUP: "LOOKUP", FORGET: "FORGET", GETATTR: "GETATTR", OPEN: "OPEN",
         READ: "READ", WRITE: "WRITE", RELEASE: "RELEASE", FLUSH: "FLUSH",
         INIT: "INIT", OPENDIR: "OPENDIR", READDIR: "READDIR",
         RELEASEDIR: "RELEASEDIR", DESTROY: "DESTROY",
         BATCH_FORGET: "BATCH_FORGET", SETUPMAPPING: "SETUPMAPPING",
         REMOVEMAPPING: "REMOVEMAPPING"}

FUSE_MAP_ALIGNMENT = 1 << 26
SETUPMAPPING_FLAG_WRITE = 1 << 0
NOTIFY_INVAL_INODE, NOTIFY_INVAL_ENTRY, NOTIFY_DELETE = 2, 3, 6

IN_HEADER = struct.Struct("<IIQQIIIHH")
OUT_HEADER = struct.Struct("<IiQ")


class Reply(Exception):
    """A FUSE error (positive errno) for the request being handled."""

    def __init__(self, err):
        self.err = err


class Node:
    def __init__(self, nodeid, parent, name, path, key):
        self.nodeid = nodeid
        self.parent = parent
        self.name = name
        self.path = path
        self.key = key
        self.nlookup = 0
        self.gone = False
        self.snap = None


def snapshot(st):
    return st.st_size, st.st_mtime_ns, st.st_ctime_ns


def fuse_attr(st):
    return struct.pack("<QQQQQQIIIIIIIIII", st.st_ino, st.st_size, st.st_blocks,
                       int(st.st_atime), int(st.st_mtime), int(st.st_ctime),
                       st.st_atime_ns % 10**9, st.st_mtime_ns % 10**9,
                       st.st_ctime_ns % 10**9, st.st_mode, st.st_nlink,
                       st.st_uid, st.st_gid, st.st_rdev, 4096, 0)


def dirent_type(mode):
    return (mode & 0o170000) >> 12


class Fs(vu.Device):
    features = 1 << FS_F_NOTIFICATION
    protocol_features = 1 << vu.PROTO_CONFIG
    num_queues = 3

    def __init__(self, root, tag, window):
        self.root = os.path.realpath(root)
        self.tag = tag
        self.window = window
        self.shmem_sizes = (window,) if window else ()
        self.ops = collections.Counter()
        self.held = collections.deque()
        self.pending = collections.deque()
        self.delivered = 0
        self.dropped = 0
        self.next_scan = 0.0
        self.init_state()

    def init_state(self):
        st = os.lstat(self.root)
        rootnode = Node(1, 1, "", "", (st.st_dev, st.st_ino))
        rootnode.nlookup = 1
        self.nodes = {1: rootnode}
        self.by_key = {rootnode.key: 1}
        self.next_node = 2
        self.handles = {}
        self.next_fh = 1
        self.maps = {}          # moffset -> (len, nodeid, foffset, writable)
        self.map_align = False

    def log(self, msg):
        print(f"fs_backend: {msg}\n", end="", flush=True)  # one write per line: threads log too

    @property
    def notifying(self):
        return self.backend.has_feature(FS_F_NOTIFICATION)

    def config(self):
        return self.tag.encode().ljust(36, b"\0")[:36] + struct.pack("<II", 1, NOTIFY_BUF_SIZE)

    @vu.serialized
    def reset(self):
        self.log("device reset")
        for fd, _, _ in self.handles.values():
            if fd is not None:
                os.close(fd)
        self.held.clear()
        self.pending.clear()
        # The front-end drops every window mapping across a reset.
        self.init_state()

    # ---- virtqueues ----

    @vu.serialized
    def started(self, q):
        if q.index == 1 and self.notifying:
            self.held.clear()
        self.kick(q)

    @vu.serialized
    def kick(self, q):
        if q.index == 1 and self.notifying:
            while (chain := q.pop()) is not None:
                self.held.append(chain)
            self.flush()
            return
        done = []
        while (chain := q.pop()) is not None:
            done.append((chain, self.request(chain)))
        if done:
            old = q.used_idx
            q.push_many(done)
            q.notify(old)

    def notify(self, code, payload, what):
        data = OUT_HEADER.pack(OUT_HEADER.size + len(payload), code, 0) + payload
        self.pending.append((data, what))
        if len(self.pending) > PENDING_MAX:
            _, lost = self.pending.popleft()
            self.dropped += 1
            self.log(f"notification dropped (queue full): {lost}")
        self.flush()

    def flush(self):
        q = self.backend.queues[1]
        if not q.active:
            return
        sent = []
        while self.pending and self.held:
            data, what = self.pending.popleft()
            chain = self.held.popleft()
            if chain.write_len < len(data):
                self.dropped += 1
                self.log(f"notification dropped (buffer of {chain.write_len} bytes): {what}")
                sent.append((chain, 0))
                continue
            sent.append((chain, chain.write(data)))
            self.delivered += 1
            self.log(f"notify {what}")
        if sent:
            old = q.used_idx
            q.push_many(sent)
            q.notify(old)

    # ---- host change scan ----

    @vu.serialized
    def timeout(self):
        if not self.notifying or len(self.nodes) == 1:
            return None
        return max(0.0, self.next_scan - time.monotonic())

    @vu.serialized
    def tick(self):
        now = time.monotonic()
        if not self.notifying or now < self.next_scan:
            return
        self.next_scan = now + SCAN
        for node in list(self.nodes.values()):
            if node.nodeid == 1 or node.gone:
                continue
            name = node.name.encode()
            try:
                st = os.lstat(self.host(node.path))
            except FileNotFoundError:
                node.gone = True
                self.by_key.pop(node.key, None)
                self.notify(NOTIFY_DELETE,
                            struct.pack("<QQII", node.parent, node.nodeid, len(name), 0) + name + b"\0",
                            f"DELETE parent={node.parent} child={node.nodeid} name={node.name}")
                continue
            if (st.st_dev, st.st_ino) != node.key:
                node.gone = True
                self.by_key.pop(node.key, None)
                self.notify(NOTIFY_INVAL_ENTRY,
                            struct.pack("<QII", node.parent, len(name), 0) + name + b"\0",
                            f"INVAL_ENTRY parent={node.parent} name={node.name}")
                continue
            snap = snapshot(st)
            if snap != node.snap:
                node.snap = snap
                self.notify(NOTIFY_INVAL_INODE, struct.pack("<Qqq", node.nodeid, 0, -1),
                            f"INVAL_INODE node={node.nodeid} ({node.name}) size={st.st_size}")

    # ---- requests ----

    def host(self, path):
        return os.path.join(self.root, path) if path else self.root

    def node(self, nodeid):
        n = self.nodes.get(nodeid)
        if n is None:
            raise Reply(errno.ESTALE)
        return n

    def handle_of(self, fh):
        h = self.handles.get(fh)
        if h is None:
            raise Reply(errno.EBADF)
        return h

    @property
    def valid(self):
        return 3600 if self.notifying else 1

    def request(self, chain):
        req = chain.read()
        if len(req) < IN_HEADER.size:
            self.log(f"malformed request ({len(req)} readable bytes)")
            return 0
        _, opcode, unique, nodeid, _, _, _, _, _ = IN_HEADER.unpack_from(req)
        args = req[IN_HEADER.size:]
        self.ops[NAMES.get(opcode, f"op{opcode}")] += 1
        if opcode in (FORGET, BATCH_FORGET):
            self.forget(opcode, nodeid, args)
            return 0
        try:
            out = self.dispatch(opcode, nodeid, args)
            err = 0
        except Reply as r:
            out, err = b"", r.err
            self.log(f"{NAMES.get(opcode, f'op{opcode}')} node={nodeid} -> -{errno.errorcode.get(err, err)}")
        except OSError as e:
            out, err = b"", e.errno
            self.log(f"{NAMES.get(opcode, f'op{opcode}')} node={nodeid} -> -{errno.errorcode.get(err, err)}")
        if len(out) > chain.write_len - OUT_HEADER.size:
            self.log(f"reply of {len(out)} bytes does not fit {chain.write_len - OUT_HEADER.size}")
            out, err = b"", errno.EIO
        return chain.write(OUT_HEADER.pack(OUT_HEADER.size + len(out), -err, unique) + out)

    def forget(self, opcode, nodeid, args):
        if opcode == FORGET:
            items = [(nodeid, struct.unpack_from("<Q", args)[0])]
        else:
            count, = struct.unpack_from("<I", args)
            items = [struct.unpack_from("<QQ", args, 8 + 16 * i) for i in range(count)]
        for nid, n in items:
            node = self.nodes.get(nid)
            if node is None or nid == 1:
                self.log(f"FORGET node={nid} nlookup={n} (unknown)")
                continue
            node.nlookup -= n
            self.log(f"FORGET node={nid} ({node.name}) nlookup={n} left={node.nlookup}")
            if node.nlookup <= 0:
                del self.nodes[nid]
                if self.by_key.get(node.key) == nid:
                    del self.by_key[node.key]

    def dispatch(self, op, nodeid, args):
        if op == INIT:
            return self.init(args)
        if op == DESTROY:
            return b""
        if op == LOOKUP:
            return self.lookup(nodeid, args.split(b"\0", 1)[0].decode())
        if op == GETATTR:
            st = os.lstat(self.host(self.node(nodeid).path))
            return struct.pack("<QII", self.valid, 0, 0) + fuse_attr(st)
        if op in (OPEN, OPENDIR):
            flags, _ = struct.unpack_from("<II", args)
            return self.open(op, self.node(nodeid), flags)
        if op == READ:
            fh, off, size = struct.unpack_from("<QQI", args)
            fd, _, _ = self.handle_of(fh)
            data = os.pread(fd, size, off)
            self.log(f"READ node={nodeid} ({self.node(nodeid).name}) off={off} size={size} -> {len(data)}")
            return data
        if op == WRITE:
            fh, off, size = struct.unpack_from("<QQI", args)
            fd, _, _ = self.handle_of(fh)
            n = os.pwrite(fd, args[40:40 + size], off)
            node = self.node(nodeid)
            node.snap = snapshot(os.fstat(fd))
            self.log(f"WRITE node={nodeid} ({node.name}) off={off} size={size} -> {n}")
            return struct.pack("<II", n, 0)
        if op == FLUSH:
            self.handle_of(struct.unpack_from("<Q", args)[0])
            return b""
        if op in (RELEASE, RELEASEDIR):
            fh, = struct.unpack_from("<Q", args)
            fd, _, _ = self.handle_of(fh)
            del self.handles[fh]
            if fd is not None:
                os.close(fd)
            return b""
        if op == READDIR:
            fh, off, size = struct.unpack_from("<QQI", args)
            _, entries, _ = self.handle_of(fh)
            return self.readdir(entries, off, size)
        if op == SETUPMAPPING:
            return self.setupmapping(nodeid, args)
        if op == REMOVEMAPPING:
            return self.removemapping(args)
        raise Reply(errno.ENOSYS)

    def init(self, args):
        major, minor, readahead, flags = struct.unpack_from("<IIII", args)
        if major != 7:
            raise Reply(errno.EPROTO)
        self.map_align = bool(self.window and flags & FUSE_MAP_ALIGNMENT)
        oflags = FUSE_MAP_ALIGNMENT if self.map_align else 0
        self.log(f"INIT {major}.{minor} flags={flags:#x} -> flags={oflags:#x} "
                 f"window={self.window} notifications={int(self.notifying)}")
        return struct.pack("<IIIIHHIIHHII24x", 7, min(minor, 38), readahead, oflags,
                           16, 12, MAX_WRITE, 1, MAX_WRITE // 4096,
                           MAP_ALIGNMENT if self.map_align else 0, 0, 0)

    def lookup(self, parent, name):
        p = self.node(parent)
        if not name or "/" in name or name in (".", ".."):
            raise Reply(errno.EINVAL)
        path = os.path.join(p.path, name) if p.path else name
        try:
            st = os.lstat(self.host(path))
        except FileNotFoundError:
            raise Reply(errno.ENOENT) from None
        key = (st.st_dev, st.st_ino)
        nid = self.by_key.get(key)
        if nid is None:
            nid = self.next_node
            self.next_node += 1
            self.nodes[nid] = Node(nid, parent, name, path, key)
            self.by_key[key] = nid
        node = self.nodes[nid]
        node.parent, node.name, node.path = parent, name, path
        node.nlookup += 1
        node.snap = snapshot(st)
        self.log(f"LOOKUP parent={parent} name={name} -> node={nid} nlookup={node.nlookup}")
        return struct.pack("<QQQQII", nid, 0, self.valid, self.valid, 0, 0) + fuse_attr(st)

    def open(self, op, node, flags):
        fh = self.next_fh
        self.next_fh += 1
        if op == OPENDIR:
            names = sorted(os.listdir(self.host(node.path)))
            entries = []
            for i, n in enumerate([".", ".."] + names):
                st = os.lstat(os.path.join(self.host(node.path), n))
                entries.append((st.st_ino, i + 1, dirent_type(st.st_mode), n.encode()))
            self.handles[fh] = (None, entries, 0)
        else:
            acc = flags & os.O_ACCMODE
            fd = os.open(self.host(node.path), acc | os.O_NOFOLLOW)
            self.handles[fh] = (fd, node.nodeid, acc)
        self.log(f"{NAMES[op]} node={node.nodeid} ({node.name}) flags={flags:#x} -> fh={fh}")
        return struct.pack("<QII", fh, 0, 0)

    def readdir(self, entries, off, size):
        out = b""
        for ino, nxt, dtype, name in entries[off:]:
            rec = struct.pack("<QQII", ino, nxt, len(name), dtype) + name
            rec += b"\0" * (-len(rec) % 8)
            if len(out) + len(rec) > size:
                break
            out += rec
        return out

    def setupmapping(self, nodeid, args):
        fh, foff, length, flags, moff = struct.unpack_from("<QQQQQ", args)
        node = self.node(nodeid)
        if not self.map_align:
            raise Reply(errno.ENOSYS)
        fd, hnode, acc = self.handle_of(fh)
        if fd is None or hnode != nodeid:
            raise Reply(errno.EBADF)
        mask = (1 << MAP_ALIGNMENT) - 1
        if (foff | moff | length) & mask or not length or moff + length > self.window:
            raise Reply(errno.EINVAL)
        writable = bool(flags & SETUPMAPPING_FLAG_WRITE)
        if writable and acc == os.O_RDONLY:
            raise Reply(errno.EACCES)
        if foff + length > os.fstat(fd).st_size:
            raise Reply(errno.EINVAL)
        for m, (mlen, _, _, _) in sorted(self.maps.items()):
            if m < moff + length and moff < m + mlen:
                self.unmap(m, "replaced")
        mfd = os.open(self.host(node.path), os.O_RDWR | os.O_NOFOLLOW)
        try:
            ok = self.backend.shmem_map(SHMCAP_ID_CACHE, mfd, foff, moff, length, writable)
        finally:
            os.close(mfd)
        what = (f"node={nodeid} ({node.name}) foff={foff:#x} moff={moff:#x} "
                f"len={length:#x} {'rw' if writable else 'ro'}")
        if not ok:
            self.log(f"SETUPMAPPING {what} -> front-end refused")
            raise Reply(errno.EIO)
        self.maps[moff] = (length, nodeid, foff, writable)
        self.log(f"SETUPMAPPING {what}")
        return b""

    def unmap(self, moff, why):
        length, nodeid, foff, _ = self.maps.pop(moff)
        if not self.backend.shmem_unmap(SHMCAP_ID_CACHE, moff, length):
            self.log(f"unmap moff={moff:#x} len={length:#x} -> front-end refused")
            raise Reply(errno.EIO)
        self.log(f"unmap moff={moff:#x} len={length:#x} node={nodeid} foff={foff:#x} ({why})")

    def removemapping(self, args):
        count, = struct.unpack_from("<I", args)
        if len(args) < 4 + 16 * count:
            raise Reply(errno.EINVAL)
        for i in range(count):
            moff, length = struct.unpack_from("<QQ", args, 4 + 16 * i)
            m = self.maps.get(moff)
            if m is None or m[0] != length:
                self.log(f"REMOVEMAPPING moff={moff:#x} len={length:#x} -> no such mapping")
                raise Reply(errno.EINVAL)
            self.log(f"REMOVEMAPPING moff={moff:#x} len={length:#x}")
            self.unmap(moff, "removed")
        return b""

    def summary(self):
        ops = " ".join(f"{k}={v}" for k, v in sorted(self.ops.items()))
        self.log(f"summary {ops} notifications={self.delivered} "
                 f"dropped={self.dropped} mappings={len(self.maps)}")


def main():
    ap = argparse.ArgumentParser(usage=__doc__.rsplit("usage: ", 1)[1])
    ap.add_argument("socket")
    ap.add_argument("dir")
    ap.add_argument("--tag", default="r0fs")
    ap.add_argument("--dax-window", type=int, default=0)
    a = ap.parse_args()
    dev = Fs(a.dir, a.tag, a.dax_window)
    try:
        vu.serve(dev, a.socket)
    finally:
        dev.summary()


if __name__ == "__main__":
    main()
