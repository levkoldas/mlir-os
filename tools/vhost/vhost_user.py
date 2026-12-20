"""vhost-user back-end library for the verify cases' device models.

Implements the back-end side of the vhost-user protocol (QEMU
docs/interop/vhost-user.rst) over a UNIX stream socket on which QEMU
connects as the front-end, and the device side of split virtqueues
(virtio 1.2 §2.7) in guest memory that QEMU shares as file descriptors
(`-object memory-backend-memfd,share=on`):

  * messages GET/SET_FEATURES, GET/SET_PROTOCOL_FEATURES, SET_OWNER,
    RESET_OWNER, SET_MEM_TABLE, SET_VRING_NUM/ADDR/BASE, GET_VRING_BASE
    (stops the ring), SET_VRING_KICK/CALL/ERR, GET_QUEUE_NUM,
    SET_VRING_ENABLE, GET_CONFIG/SET_CONFIG, RESET_DEVICE; REPLY_ACK is
    honoured for every request that does not have a reply of its own;
  * VIRTIO Shared Memory Regions (vhost-user.rst VHOST_USER_PROTOCOL_F_SHMEM,
    QEMU 10.2+): a device naming `shmem_sizes` gets BACKEND_REQ,
    BACKEND_SEND_FD and SHMEM offered, answers GET_SHMEM_CONFIG (44) with
    them, keeps the back-end channel of SET_BACKEND_REQ_FD (21) and maps /
    unmaps file ranges with BACKEND_SHMEM_MAP (9) / _UNMAP (10)
    (`shmem_map`, `shmem_unmap`, synchronous with REPLY_ACK);
  * ring states (vhost-user.rst "Ring states"): started by
    SET_VRING_KICK, stopped by GET_VRING_BASE, enabled/disabled by
    SET_VRING_ENABLE (all rings enabled when the front-end acks features
    without VHOST_USER_F_PROTOCOL_FEATURES);
  * descriptor chains with VIRTQ_DESC_F_NEXT and indirect tables
    (VIRTIO_RING_F_INDIRECT_DESC, §2.7.5.3), notification suppression in
    both directions with VIRTIO_RING_F_EVENT_IDX (§2.7.7, §2.7.10:
    avail_event written after draining, used_event / vring_need_event
    before signalling the call eventfd) or the flags words without it.

Ring addresses arrive as front-end virtual addresses and buffers as guest
physical addresses; both are translated through the memory table.  A
device model subclasses Device: it names its virtio feature bits, the
protocol features it needs, its queue count and configuration space, and
handles kicks (`kick(q)`), ring start (`started(q)`: once per ring
incarnation, when it is both started and enabled, whichever of
SET_VRING_KICK and SET_VRING_ENABLE comes last, so buffers a device held
from an earlier incarnation are dropped there even when QEMU restarts a
disabled ring and enables it afterwards), timers (`timeout()` / `tick()`)
and resets.  `serve(device, path)` serves the front-end until
it disconnects.

Threads (the DPDK / QEMU multiqueue vhost-user back-end design: rings are
independent pollers, the protocol socket is a control plane): the
control thread reads and answers the front-end's messages; every started
ring has a worker thread (QueueWorker) blocked in poll() on the ring's
kick eventfd that runs the device's hooks for that ring and signals the
ring's call eventfd itself; a timer thread runs the device's tick().  A
ring stop (GET_VRING_BASE, RESET_DEVICE, a replacing SET_VRING_KICK)
stops and joins the ring's worker before the ring state is torn down, so
a hook never sees a half-stopped ring.  Every Virtqueue has a lock for
its ring state, every Device a lock for its model state (Device's
docstring).  On the free-threaded CPython build (3.13t+,
sys._is_gil_enabled() False) the rings run truly in parallel; with the
GIL they still overlap whatever blocks or releases it (eventfd waits,
disk I/O, hashing and copying of large buffers).  Single-ring devices
take the same path with one worker.  The first exception of any thread
ends the back-end: run() joins every thread and raises it.

Costs: popping a chain is O(descriptors); copying is O(bytes); a kick is
one poll() wake-up of its ring's worker, O(1) in the number of rings.
Measured (net_backend --pairs 4, net-mq case, 20-CPU host at load
59-67): docs/SPEC.md 27.6 "Host helpers".
"""

import collections
import errno
import functools
import mmap
import os
import select
import socket
import struct
import threading
import time

VIRTIO_F_VERSION_1 = 32
VIRTIO_RING_F_INDIRECT_DESC = 28
VIRTIO_RING_F_EVENT_IDX = 29
VHOST_USER_F_PROTOCOL_FEATURES = 30

PROTO_MQ = 0
PROTO_REPLY_ACK = 3
PROTO_BACKEND_REQ = 5
PROTO_CONFIG = 9
PROTO_BACKEND_SEND_FD = 10
PROTO_RESET_DEVICE = 13
PROTO_SHMEM = 22

GET_FEATURES = 1
SET_FEATURES = 2
SET_OWNER = 3
RESET_OWNER = 4
SET_MEM_TABLE = 5
SET_VRING_NUM = 8
SET_VRING_ADDR = 9
SET_VRING_BASE = 10
GET_VRING_BASE = 11
SET_VRING_KICK = 12
SET_VRING_CALL = 13
SET_VRING_ERR = 14
GET_PROTOCOL_FEATURES = 15
SET_PROTOCOL_FEATURES = 16
GET_QUEUE_NUM = 17
SET_VRING_ENABLE = 18
SET_BACKEND_REQ_FD = 21
GET_CONFIG = 24
SET_CONFIG = 25
RESET_DEVICE = 34
GET_SHMEM_CONFIG = 44

# Back-end -> front-end requests (the back-end channel).
BACKEND_SHMEM_MAP = 9
BACKEND_SHMEM_UNMAP = 10
SHMEM_MAX_REGIONS = 256
SHMEM_MAP_RW = 1
BACKEND_REPLY_SECONDS = 5

FLAG_VERSION = 0x1
FLAG_REPLY = 0x4
FLAG_NEED_REPLY = 0x8
VRING_NOFD = 0x100

DESC_F_NEXT = 1
DESC_F_WRITE = 2
DESC_F_INDIRECT = 4
AVAIL_F_NO_INTERRUPT = 1
USED_F_NO_NOTIFY = 1


def full_fence(lock):
    """An atomic read-modify-write (acquiring an unheld plain lock is a locked
    compare-exchange in CPython, also in the free-threaded build) orders a
    store before a later load on x86 (store->load needs a full fence; TSO
    keeps the others).  `lock` is the caller's own plain Lock, so rings on
    different threads do not contend on one fence word."""
    lock.acquire()
    lock.release()


class ProtocolError(Exception):
    pass


class GuestMemory:
    """Memory table regions: (gpa, size, uva, mapping)."""

    def __init__(self):
        self.regions = []

    def load(self, payload, fds):
        nregions, = struct.unpack_from("<I", payload, 0)
        if nregions != len(fds):
            raise ProtocolError(f"SET_MEM_TABLE: {nregions} regions, {len(fds)} fds")
        # Old mappings are dropped, not closed: ring views may still export
        # them until the rings are re-mapped.
        self.regions = []
        for i in range(nregions):
            gpa, size, uva, off = struct.unpack_from("<QQQQ", payload, 8 + 32 * i)
            page = off & ~(mmap.PAGESIZE - 1)
            m = mmap.mmap(fds[i], size + (off - page), mmap.MAP_SHARED,
                          mmap.PROT_READ | mmap.PROT_WRITE, offset=page)
            os.close(fds[i])
            view = memoryview(m)[off - page:]
            self.regions.append((gpa, size, uva, view))

    def _find(self, addr, length, key):
        for r in self.regions:
            base = r[key]
            if base <= addr and addr + length <= base + r[1]:
                return r[3][addr - base:addr - base + length]
        raise ProtocolError(f"address {addr:#x}+{length} outside guest memory")

    def gpa(self, addr, length):
        return self._find(addr, length, 0)

    def uva(self, addr, length):
        return self._find(addr, length, 2)


class Chain:
    """One available descriptor chain: readable then writable segments."""

    def __init__(self, head, readable, writable):
        self.head = head
        self.readable = readable
        self.writable = writable

    def read(self):
        return b"".join(self.readable)

    @property
    def read_len(self):
        return sum(len(s) for s in self.readable)

    @property
    def write_len(self):
        return sum(len(s) for s in self.writable)

    def write(self, data, offset=0):
        """Copies data into the writable segments at `offset`; returns the
        bytes copied (short when the segments end first)."""
        done = 0
        for seg in self.writable:
            if offset >= len(seg):
                offset -= len(seg)
                continue
            n = min(len(seg) - offset, len(data) - done)
            seg[offset:offset + n] = data[done:done + n]
            done += n
            offset = 0
            if done == len(data):
                break
        return done


class Virtqueue:
    """One split virtqueue.  `lock` (re-entrant) guards the ring state and
    the call fd: pop, push, push_many, complete and notify take it, so any
    thread may pop or complete chains (a request worker completing on an
    event ring, the timer thread finishing a period).  A device keeps a
    sequence of ring operations atomic (pop several, roll last_avail back)
    by holding `q.lock` around it; lock order: device locks, then ring
    locks.  The ring's worker (QueueWorker) runs the device's hooks for the
    ring; a stopped ring (GET_VRING_BASE, RESET_DEVICE) has no views, pops
    nothing and drops completions (the front-end owns the ring again)."""

    def __init__(self, backend, index):
        self.backend = backend
        self.index = index
        self.num = 0
        self.desc_uva = self.avail_uva = self.used_uva = 0
        self.last_avail = 0
        self.used_idx = 0
        self.kick_fd = None
        self.call_fd = None
        self.started = False
        self.enabled = False
        self.fresh = False      # started, device.started() not yet run
        self.desc = self.avail = self.used = None
        self.lock = threading.RLock()
        self.fence = threading.Lock()
        self.worker = None

    @property
    def mem(self):
        return self.backend.mem

    def map(self):
        """Views of the rings through the current memory table (also after
        SET_MEM_TABLE replaces it while chains are being served: the ring
        indices stay)."""
        n = self.num
        with self.lock:
            self.desc = self.mem.uva(self.desc_uva, 16 * n)
            self.avail = self.mem.uva(self.avail_uva, 6 + 2 * n)
            self.used = self.mem.uva(self.used_uva, 6 + 8 * n)

    @property
    def event_idx(self):
        return self.backend.has_feature(VIRTIO_RING_F_EVENT_IDX)

    @property
    def active(self):
        return self.started and self.enabled and self.desc is not None

    def avail_idx(self):
        return struct.unpack_from("<H", self.avail, 2)[0]

    def has_avail(self):
        return self.avail_idx() != self.last_avail

    def _walk(self, table, i, readable, writable, nested):
        count = 0
        limit = len(table) // 16
        while True:
            if i >= limit or count >= limit:
                raise ProtocolError(f"queue {self.index}: bad descriptor {i}")
            addr, length, flags, nxt = struct.unpack_from("<QIHH", table, 16 * i)
            count += 1
            if flags & DESC_F_INDIRECT:
                if nested or flags & DESC_F_NEXT or length % 16:
                    raise ProtocolError(f"queue {self.index}: bad indirect descriptor")
                self._walk(self.mem.gpa(addr, length), 0, readable, writable, True)
                return
            seg = self.mem.gpa(addr, length)
            if flags & DESC_F_WRITE:
                writable.append(seg)
            elif writable:
                raise ProtocolError(f"queue {self.index}: readable after writable")
            else:
                readable.append(seg)
            if not flags & DESC_F_NEXT:
                return
            i = nxt

    def pop(self):
        """Next available chain, or None (re-enabling driver notifications
        first so a buffer published meanwhile is not missed)."""
        with self.lock:
            if not self.active:
                return None
            if not self.has_avail():
                self.enable_notify()
                if not self.has_avail():
                    return None
            slot = self.last_avail % self.num
            head, = struct.unpack_from("<H", self.avail, 4 + 2 * slot)
            self.last_avail = (self.last_avail + 1) & 0xFFFF
            readable, writable = [], []
            self._walk(self.desc, head, readable, writable, False)
            return Chain(head, readable, writable)

    def enable_notify(self):
        if self.event_idx:
            struct.pack_into("<H", self.used, 4 + 8 * self.num, self.last_avail)
        else:
            struct.pack_into("<H", self.used, 0, 0)
        full_fence(self.fence)

    def push(self, chain, written):
        """Returns a chain with `written` bytes in its writable part; the
        used index is published at once (call notify() afterwards)."""
        self.push_many(((chain, written),))

    def push_many(self, items):
        """Publishes several (chain, written) pairs with one index update."""
        with self.lock:
            if self.used is None:
                return
            for chain, written in items:
                slot = self.used_idx % self.num
                struct.pack_into("<II", self.used, 4 + 8 * slot, chain.head, written)
                self.used_idx = (self.used_idx + 1) & 0xFFFF
            struct.pack_into("<H", self.used, 2, self.used_idx)

    def notify(self, old_used):
        """Signals the driver for the used entries published since
        `old_used` unless it suppressed the interrupt."""
        with self.lock:
            if self.call_fd is None or self.avail is None or old_used == self.used_idx:
                return
            full_fence(self.fence)
            if self.event_idx:
                event, = struct.unpack_from("<H", self.avail, 4 + 2 * self.num)
                new = self.used_idx
                if ((new - event - 1) & 0xFFFF) >= ((new - old_used) & 0xFFFF):
                    return
            else:
                flags, = struct.unpack_from("<H", self.avail, 0)
                if flags & AVAIL_F_NO_INTERRUPT:
                    return
            os.write(self.call_fd, struct.pack("<Q", 1))

    def complete(self, chain, written):
        with self.lock:
            old = self.used_idx
            self.push(chain, written)
            self.notify(old)

    def set_call(self, fd):
        with self.lock:
            if self.call_fd is not None:
                os.close(self.call_fd)
            self.call_fd = fd

    def start(self, kick_fd):
        """SET_VRING_KICK: (re)starts the ring with a new worker; the device's
        started() hook runs on it first when the ring is enabled."""
        self.stop_worker()
        with self.lock:
            if self.kick_fd is not None:
                os.close(self.kick_fd)
            self.kick_fd = kick_fd
            self.map()
            # The used index is the ring's own (libvhost-user and DPDK read
            # it at ring start): after a stop that dropped popped chains
            # still held by the device (event buffers), last_avail is ahead
            # of it, and publishing from last_avail would expose used
            # entries never written.
            self.used_idx, = struct.unpack_from("<H", self.used, 2)
            self.started = True
            self.fresh = not self.enabled
        self.worker = QueueWorker(self, kick_fd)
        if self.enabled:
            self.worker.post(self.backend.device.started, self)
        self.worker.start()

    def stop_worker(self):
        """Stops and joins the ring's worker: no hook of this ring runs
        afterwards and none is half done."""
        if self.worker is not None:
            self.worker.stop()
            self.worker = None

    def stop(self):
        self.stop_worker()
        with self.lock:
            self.started = False
            self.fresh = False
            self.desc = self.avail = self.used = None
            if self.kick_fd is not None:
                os.close(self.kick_fd)
                self.kick_fd = None


class QueueWorker:
    """The thread of one started ring (the DPDK / QEMU multiqueue vhost-user
    model: one poller per ring).  It blocks in poll() on the ring's kick
    eventfd and its own wake eventfd and runs, in order, the hooks the
    control thread posted (started, enabled) and device.kick(q) for a kick,
    so the hooks of one ring never overlap and rings run in parallel; it
    signals the ring's call fd itself (Virtqueue.notify).  After every
    batch it wakes the timer thread, which re-evaluates device.timeout()
    (the single-threaded loop's tick after every event).  stop() sets the
    stop flag, wakes and joins the thread: hooks posted before stop() still
    run, a kick pending at stop() does not.  An exception ends the
    back-end (Backend.fail)."""

    def __init__(self, q, kick_fd):
        self.q = q
        self.kick_fd = kick_fd
        self.wake_fd = os.eventfd(0, os.EFD_NONBLOCK | os.EFD_CLOEXEC)
        self.posted = collections.deque()
        self.stopping = False
        self.thread = threading.Thread(target=self.run, name=f"vring{q.index}")

    def start(self):
        self.thread.start()

    def post(self, hook, *args):
        self.posted.append((hook, args))
        os.eventfd_write(self.wake_fd, 1)

    def stop(self):
        self.stopping = True
        os.eventfd_write(self.wake_fd, 1)
        self.thread.join()
        os.close(self.wake_fd)

    def run(self):
        q = self.q
        backend = q.backend
        try:
            poller = select.poll()
            poller.register(self.wake_fd, select.POLLIN)
            if self.kick_fd is not None:
                poller.register(self.kick_fd, select.POLLIN)
            while True:
                kicked = False
                for fd, _ in poller.poll():
                    try:
                        os.read(fd, 8)
                    except BlockingIOError:
                        continue
                    kicked |= fd == self.kick_fd
                while self.posted:
                    hook, args = self.posted.popleft()
                    hook(*args)
                if self.stopping:
                    return
                if kicked and q.active:
                    backend.device.kick(q)
                backend.timer.wake()
        except BaseException as e:
            backend.fail(e)


class Timer:
    """The device timer thread: sleeps device.timeout() seconds (None:
    until woken), then runs device.tick().  Workers and the control thread
    wake it after every event so a deadline a hook armed is seen at once."""

    def __init__(self, backend):
        self.backend = backend
        self.event = threading.Event()
        self.stopping = False
        self.thread = threading.Thread(target=self.run, name="timer")

    def wake(self):
        self.event.set()

    def stop(self):
        self.stopping = True
        self.event.set()
        if self.thread.ident is not None:
            self.thread.join()

    def run(self):
        d = self.backend.device
        try:
            while True:
                self.event.wait(d.timeout())
                self.event.clear()
                if self.stopping:
                    return
                d.tick()
        except BaseException as e:
            self.backend.fail(e)


def serialized(method):
    """Runs a device method under the device's `lock` (re-entrant): for a
    device model whose state is one machine shared by its rings and timer
    (event rings fed by request rings, timers completing chains)."""
    @functools.wraps(method)
    def run(self, *args):
        with self.lock:
            return method(self, *args)
    return run


class Device:
    """Device model base: override the class attributes and hooks.

    Threads (Backend): started / enabled / kick of ring q run on q's worker
    (never two at once for one ring, rings in parallel), timeout / tick on
    the timer thread, config / set_config / reset on the control thread
    (reset after every worker stopped).  A device guards what these
    threads share: `self.lock` (re-entrant, set by attach) with
    @serialized, finer locks of its own, and Virtqueue.lock for multi-step
    ring sequences on a ring other threads use too."""

    features = 0                  # device-specific virtio feature bits
    protocol_features = 0         # VHOST_USER_PROTOCOL_F_* bits beyond REPLY_ACK
    num_queues = 1
    queue_num = 1                 # GET_QUEUE_NUM answer (with PROTO_MQ)
    shmem_sizes = ()              # VIRTIO Shared Memory Region sizes by shmid

    def attach(self, backend):
        self.backend = backend
        self.lock = threading.RLock()

    def config(self):
        return b""

    def set_config(self, offset, data):
        raise ProtocolError("configuration space is read-only")

    def started(self, q):
        """Ring q was started (and may already hold buffers)."""
        self.kick(q)

    def kick(self, q):
        raise NotImplementedError

    def enabled(self, q, on):
        if on:
            self.kick(q)

    def reset(self):
        pass

    def timeout(self):
        """Longest wait (seconds) before the timer thread calls tick(), or
        None (until the next event)."""
        return None

    def tick(self):
        """Runs on the timer thread after every event and timeout (device
        timers check their own deadlines)."""


class Backend:
    def __init__(self, device):
        self.device = device
        self.mem = GuestMemory()
        self.queues = [Virtqueue(self, i) for i in range(device.num_queues)]
        self.acked = 0
        self.protocol = 0
        self.conn = None
        self.backend_chan = None      # SET_BACKEND_REQ_FD socket
        self.chan_lock = threading.Lock()
        self.mem_tables = 0           # SET_MEM_TABLE messages handled
        self.mem_cond = threading.Condition()
        self.timer = Timer(self)
        self.error = None             # first exception of any thread
        self.error_lock = threading.Lock()
        device.attach(self)

    def offered(self):
        return (self.device.features | (1 << VIRTIO_F_VERSION_1)
                | (1 << VIRTIO_RING_F_INDIRECT_DESC) | (1 << VIRTIO_RING_F_EVENT_IDX)
                | (1 << VHOST_USER_F_PROTOCOL_FEATURES))

    def has_feature(self, bit):
        return bool(self.acked >> bit & 1)

    def queue(self, index):
        if index >= len(self.queues):
            raise ProtocolError(f"vring {index} out of range")
        return self.queues[index]

    def _recv(self):
        fds = []
        hdr = b""
        while len(hdr) < 12:
            msg, anc, _, _ = self.conn.recvmsg(12 - len(hdr), socket.CMSG_SPACE(8 * 4))
            if not msg:
                return None
            hdr += msg
            for level, kind, data in anc:
                if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                    fds += list(struct.unpack(f"<{len(data) // 4}i", data[:len(data) - len(data) % 4]))
        req, flags, size = struct.unpack("<III", hdr)
        payload = b""
        while len(payload) < size:
            chunk = self.conn.recv(size - len(payload))
            if not chunk:
                raise ProtocolError("connection closed inside a message")
            payload += chunk
        return req, flags, payload, fds

    def _reply(self, req, payload):
        self.conn.sendall(struct.pack("<III", req, FLAG_VERSION | FLAG_REPLY, len(payload)) + payload)

    def _ring_fd(self, payload, fds):
        v, = struct.unpack_from("<Q", payload)
        q = self.queue(v & 0xFF)
        fd = None if v & VRING_NOFD else fds[0]
        return q, fd

    def handle(self, req, flags, payload, fds):
        """Returns the reply payload (bytes) or None for requests without
        their own reply."""
        d = self.device
        if req == GET_FEATURES:
            return struct.pack("<Q", self.offered())
        if req == SET_FEATURES:
            v, = struct.unpack_from("<Q", payload)
            extra = v & ~self.offered()
            if extra:
                raise ProtocolError(f"front-end acked unoffered features {extra:#x}")
            self.acked = v
            if not v >> VHOST_USER_F_PROTOCOL_FEATURES & 1:
                for q in self.queues:
                    q.enabled = True
            return None
        if req == GET_PROTOCOL_FEATURES:
            shmem = 0
            if d.shmem_sizes:
                shmem = 1 << PROTO_BACKEND_REQ | 1 << PROTO_BACKEND_SEND_FD | 1 << PROTO_SHMEM
            return struct.pack("<Q", d.protocol_features | shmem | 1 << PROTO_REPLY_ACK)
        if req == SET_PROTOCOL_FEATURES:
            self.protocol, = struct.unpack_from("<Q", payload)
            return None
        if req == SET_OWNER:
            return None
        if req in (RESET_OWNER, RESET_DEVICE):
            for q in self.queues:
                q.stop()
                q.enabled = False
                q.last_avail = 0
            d.reset()
            return None
        if req == SET_MEM_TABLE:
            # Running rings are re-mapped in place: old and new views alias
            # the same shared guest RAM (old mappings stay mapped), so a
            # worker using either is correct.
            self.mem.load(payload, fds)
            for q in self.queues:
                with q.lock:
                    if q.desc is not None:
                        q.map()
            with self.mem_cond:
                self.mem_tables += 1
                self.mem_cond.notify_all()
            return None
        if req == SET_VRING_NUM:
            i, n = struct.unpack_from("<II", payload)
            q = self.queue(i)
            with q.lock:
                q.num = n
            return None
        if req == SET_VRING_ADDR:
            i, _, desc, used, avail, _ = struct.unpack_from("<IIQQQQ", payload)
            q = self.queue(i)
            with q.lock:
                q.desc_uva, q.used_uva, q.avail_uva = desc, used, avail
            return None
        if req == SET_VRING_BASE:
            i, base = struct.unpack_from("<II", payload)
            q = self.queue(i)
            with q.lock:
                q.last_avail = base & 0xFFFF
            return None
        if req == GET_VRING_BASE:
            i, _ = struct.unpack_from("<II", payload)
            q = self.queue(i)
            q.stop()
            return struct.pack("<II", i, q.last_avail)
        if req == SET_VRING_KICK:
            q, fd = self._ring_fd(payload, fds)
            q.start(fd)
            return None
        if req == SET_VRING_CALL:
            q, fd = self._ring_fd(payload, fds)
            q.set_call(fd)
            return None
        if req == SET_VRING_ERR:
            for fd in fds:
                os.close(fd)
            return None
        if req == GET_QUEUE_NUM:
            return struct.pack("<Q", d.queue_num)
        if req == SET_VRING_ENABLE:
            i, on = struct.unpack_from("<II", payload)
            q = self.queue(i)
            q.enabled = bool(on)
            if q.started:
                # The first enable of a ring started while disabled (QEMU's
                # order after a device reset: kick, then enable) is its
                # start for the device.
                if q.enabled and q.fresh:
                    q.fresh = False
                    q.worker.post(d.started, q)
                else:
                    q.worker.post(d.enabled, q, q.enabled)
            return None
        if req == GET_CONFIG:
            off, size, cflags = struct.unpack_from("<III", payload)
            cfg = d.config()
            data = cfg[off:off + size].ljust(size, b"\0")
            return struct.pack("<III", off, size, cflags) + data
        if req == SET_CONFIG:
            off, size, _ = struct.unpack_from("<III", payload)
            d.set_config(off, payload[12:12 + size])
            return None
        if req == SET_BACKEND_REQ_FD:
            if self.backend_chan is not None:
                self.backend_chan.close()
            self.backend_chan = socket.socket(fileno=fds[0])
            return None
        if req == GET_SHMEM_CONFIG:
            sizes = list(d.shmem_sizes)
            if len(sizes) > SHMEM_MAX_REGIONS:
                raise ProtocolError(f"{len(sizes)} shared memory regions")
            nregions = sum(1 for s in sizes if s)
            sizes += [0] * (SHMEM_MAX_REGIONS - len(sizes))
            return struct.pack(f"<II{SHMEM_MAX_REGIONS}Q", nregions, 0, *sizes)
        raise ProtocolError(f"unsupported vhost-user request {req}")

    def _backend_request(self, req, payload, fds):
        """Sends `req` on the back-end channel and waits for its REPLY_ACK
        (at most BACKEND_REPLY_SECONDS).  Runs on a ring worker; the control
        thread keeps handling front-end messages meanwhile (the front-end's
        main loop may itself be waiting on one: a shared memory mapping
        changes the guest memory map, which QEMU's vhost memory listener
        sends as SET_MEM_TABLE right after its reply to the previous mapping
        request).  Requests of several workers are serialised on the
        channel.  Returns True when the front-end accepted the request."""
        if self.backend_chan is None or not self.protocol >> PROTO_SHMEM & 1:
            raise ProtocolError(f"back-end request {req} without a negotiated back-end channel")
        ack = bool(self.protocol >> PROTO_REPLY_ACK & 1)
        flags = FLAG_VERSION | (FLAG_NEED_REPLY if ack else 0)
        anc = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, struct.pack(f"<{len(fds)}i", *fds))] if fds else []
        with self.chan_lock:
            self.backend_chan.sendmsg([struct.pack("<III", req, flags, len(payload)) + payload], anc)
            if not ack:
                return True
            reply = b""
            deadline = time.monotonic() + BACKEND_REPLY_SECONDS
            while len(reply) < 20:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise ProtocolError(f"back-end request {req}: no reply in {BACKEND_REPLY_SECONDS} s")
                ready, _, _ = select.select([self.backend_chan], [], [], left)
                if ready:
                    chunk = self.backend_chan.recv(20 - len(reply))
                    if not chunk:
                        raise ProtocolError("back-end channel closed")
                    reply += chunk
        rreq, rflags, size, status = struct.unpack("<IIIQ", reply)
        if rreq != req or not rflags & FLAG_REPLY or size != 8:
            raise ProtocolError(f"back-end request {req}: reply {rreq} flags {rflags:#x} size {size}")
        return status == 0

    def _await_mem_table(self, seen):
        """QEMU (hw/virtio/vhost-user.c) acks SHMEM_MAP / _UNMAP before it
        commits the memory transaction; the commit makes the vhost memory
        listener send SET_MEM_TABLE.  Until then guest accesses to the range
        still reach the old mapping, so a mapping is in place only once the
        control thread handled the next memory table (at most
        BACKEND_REPLY_SECONDS)."""
        with self.mem_cond:
            if not self.mem_cond.wait_for(lambda: self.mem_tables != seen or self.error is not None,
                                          BACKEND_REPLY_SECONDS):
                raise ProtocolError("no SET_MEM_TABLE after a shared memory change")
            if self.mem_tables == seen:
                raise ProtocolError("front-end connection ended before SET_MEM_TABLE")

    def shmem_map(self, shmid, fd, fd_offset, shm_offset, length, writable):
        """BACKEND_SHMEM_MAP: maps fd[fd_offset, +length) at shm_offset of
        region shmid (VhostUserMMap)."""
        mmap_msg = struct.pack("<B7xQQQQ", shmid, fd_offset, shm_offset, length,
                               SHMEM_MAP_RW if writable else 0)
        seen = self.mem_tables
        ok = self._backend_request(BACKEND_SHMEM_MAP, mmap_msg, [fd])
        if ok:
            self._await_mem_table(seen)
        return ok

    def shmem_unmap(self, shmid, shm_offset, length):
        """BACKEND_SHMEM_UNMAP of one whole earlier mapping."""
        mmap_msg = struct.pack("<B7xQQQQ", shmid, 0, shm_offset, length, 0)
        seen = self.mem_tables
        ok = self._backend_request(BACKEND_SHMEM_UNMAP, mmap_msg, [])
        if ok:
            self._await_mem_table(seen)
        return ok

    def _message(self):
        m = self._recv()
        if m is None:
            return False
        req, flags, payload, fds = m
        reply = self.handle(req, flags, payload, fds)
        if reply is not None:
            self._reply(req, reply)
        elif flags & FLAG_NEED_REPLY and self.protocol >> PROTO_REPLY_ACK & 1:
            self._reply(req, struct.pack("<Q", 0))
        return True

    def fail(self, error):
        """Ends the back-end with `error` (the first one wins): a worker or
        the timer thread shuts the front-end socket down so the control
        thread's receive returns, run() stops every thread and raises it."""
        with self.error_lock:
            if self.error is not None:
                return
            self.error = error
        with self.mem_cond:
            self.mem_cond.notify_all()
        try:
            self.conn.shutdown(socket.SHUT_RDWR)
        except OSError as e:
            if e.errno != errno.ENOTCONN:   # the front-end is already gone
                raise

    def run(self, path):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(path)
        srv.listen(1)
        self.conn, _ = srv.accept()
        srv.close()
        self.timer.thread.start()
        try:
            while self.error is None and self._message():
                self.timer.wake()
        except BaseException as e:
            self.fail(e)
        finally:
            for q in self.queues:
                q.stop_worker()
            self.timer.stop()
            if self.backend_chan is not None:
                self.backend_chan.close()
            self.conn.close()
        if self.error is not None:
            raise self.error


def serve(device, path):
    """Serves one front-end connection on the UNIX socket `path`."""
    Backend(device).run(path)
