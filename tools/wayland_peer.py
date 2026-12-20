#!/usr/bin/env python3
"""Host Wayland compositor for the gpu-wayland case (test peer).

The guest's Wayland client reaches this compositor through QEMU's
virtio-gpu-rutabaga cross-domain context: rutabaga connects to SOCKET when
the guest's cross-domain context initialises its Wayland channel and
forwards the guest's bytes verbatim; the guest's buffers arrive as memfds
(rutabaga's system gralloc), one per wl_shm.create_pool, attached with
SCM_RIGHTS.

Wire protocol (https://wayland.freedesktop.org/docs/html/ch04.html): a
message is u32 object id, u32 (size << 16) | opcode, then the arguments,
size counting the 8-byte header; int, uint, fixed, object and new_id are
4 bytes little endian; string = u32 length including the NUL, the bytes,
padding to 4 (length 0 = null string); array = u32 length, the bytes,
padding to 4; fd arguments travel out of band (SCM_RIGHTS) in message
order, and may arrive with an earlier chunk of the stream than the message
carrying them, so bytes and fds are queued across recvmsg calls.
wl_registry.bind's new_id is untyped: string interface, uint version,
uint id.

Protocol subset served (requests by opcode):
  wl_display(1)   sync(0) -> wl_callback.done(serial) + delete_id;
                  get_registry(1) -> globals wl_compositor v4 (name 1),
                  wl_shm v1 (name 2), xdg_wm_base v1 (name 3)
  wl_registry     bind(0); a bound wl_shm sends wl_shm.format 0 and 1
  wl_compositor   create_surface(0), create_region(1)
  wl_region       destroy(0), add(1), subtract(2)
  wl_shm          create_pool(0: new_id, fd, size): the fd is mapped
                  read-only, MAP_SHARED
  wl_shm_pool     create_buffer(0: new_id, offset, w, h, stride, format):
                  format 0 or 1, stride >= 4 w, offset + stride h <= size;
                  destroy(1); resize(2: only growing)
  wl_buffer       destroy(0)
  wl_surface      destroy(0), attach(1), damage(2), frame(3: done(ms)
                  after the next commit), set_opaque_region(4),
                  set_input_region(5), commit(6), set_buffer_transform(7),
                  set_buffer_scale(8), damage_buffer(9, version 4)
  xdg_wm_base     destroy(0), create_positioner(1: unsupported, protocol
                  error), get_xdg_surface(2), pong(3)
  xdg_surface     destroy(0), get_toplevel(1), get_popup(2: unsupported,
                  protocol error), set_window_geometry(3), ack_configure(4)
  xdg_toplevel    destroy(0) .. set_minimized(13), all accepted
Every destroy request is answered with wl_display.delete_id.  An unknown
object or opcode, a malformed message or an invalid argument is answered
with wl_display.error and fails the run.

Checks:
  xdg      the first commit of an xdg_surface with a toplevel and no
           buffer gets xdg_toplevel.configure(0, 0, []) and
           xdg_surface.configure(serial); a buffer committed before the
           client acked that configure is xdg_surface error 3
           (unconfigured_buffer).
  ping     once the toplevel is configured (acked), xdg_wm_base.ping
           every 250 ms; a ping unanswered for 2 s fails ("no pong").
  buffers  Weston pixman-renderer semantics: the compositor reads a
           committed buffer until a later commit replaces it.  A commit
           with a newly attached buffer snapshots its pixels (h rows of
           4 w bytes from offset, stride apart) and records (w, h,
           SHA-256 of the snapshot with byte 3 of every pixel cleared,
           i.e. bytes B, G, R, 0 of each XRGB8888 pixel); then the
           previously committed buffer, when it is another one, must
           still hold its own snapshot ("client wrote buffer N while the
           compositor held it") and gets wl_buffer.release.  A buffer
           destroyed or a surface destroyed while held is checked the
           same way, and so is every held buffer at the end.
  log      BOOT_LOG is followed from a tracked offset (only once it holds
           this boot: after the client connected, since QEMU starts after
           the verify driver truncated the log).  Every "scene: presented
           WxH sha256 HEX" and "screen: presented WxH sha256 HEX" line must
           name a frame committed at W x H with that digest, at the latest
           2 s after the line was read.  With --view-pattern WxH a view
           line's digest must also be the expected frame's: the W x H test
           pattern of test_render_view centered on black
           (screendump_check.view_pattern_digest).
The run ends when the client disconnects (a connection reset counts: QEMU
exiting with pings unread), or 5 s after a log line starting
"TESTS " (the guest's verdict), or fails when no client connected within
300 s or before the verdict.

Usage: wayland_peer.py SOCKET BOOT_LOG [--view-pattern WxH]
Prints READY once SOCKET listens, then one line: "wayland_peer: commits N,
releases R, pongs P, scene ok[, view ok]" (N counts commits presenting a
buffer) and exits 0 when there was no protocol error or violation, at least
one scene line and every view line matched (at least one view line with
--view-pattern) and at least one pong came back; else prints
"wayland_peer: FAIL <reason>" and exits 1.
"""
import array
import hashlib
import mmap
import os
import select
import socket
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import ready
from screendump_check import presented, view_pattern_digest

SCENE = presented("scene")
VIEW = presented("screen")

GLOBALS = {1: ("wl_compositor", 4), 2: ("wl_shm", 1), 3: ("xdg_wm_base", 1)}
MAX_FDS = 28
CLIENT_ID_END = 0xff000000
PING_PERIOD = 0.25
PONG_LIMIT = 2.0
LINE_GRACE = 2.0
VERDICT_LINGER = 5.0
LOG_PERIOD = 0.05
CONNECT_LIMIT = 300.0

# wl_display error codes (wayland.xml)
INVALID_OBJECT, INVALID_METHOD, NO_MEMORY, IMPLEMENTATION = 0, 1, 2, 3
# wl_shm error codes
SHM_INVALID_FORMAT, SHM_INVALID_STRIDE, SHM_INVALID_FD = 0, 1, 2
# xdg_surface error codes
XS_NOT_CONSTRUCTED, XS_ALREADY_CONSTRUCTED, XS_UNCONFIGURED_BUFFER, XS_INVALID_SERIAL = 1, 2, 3, 4

# Requests per interface, indexed by opcode: (name, argument specs).
#   i int, u uint, f fixed, s string, a array, h fd,
#   o:IFACE object (o?:IFACE nullable), n:IFACE new_id, N untyped new_id
REQUESTS = {
    "wl_display": [("sync", ["n:wl_callback"]), ("get_registry", ["n:wl_registry"])],
    "wl_registry": [("bind", ["u", "N"])],
    "wl_callback": [],
    "wl_compositor": [("create_surface", ["n:wl_surface"]), ("create_region", ["n:wl_region"])],
    "wl_region": [("destroy", []), ("add", ["i", "i", "i", "i"]), ("subtract", ["i", "i", "i", "i"])],
    "wl_shm": [("create_pool", ["n:wl_shm_pool", "h", "i"])],
    "wl_shm_pool": [("create_buffer", ["n:wl_buffer", "i", "i", "i", "i", "u"]),
                    ("destroy", []), ("resize", ["i"])],
    "wl_buffer": [("destroy", [])],
    "wl_surface": [("destroy", []), ("attach", ["o?:wl_buffer", "i", "i"]),
                   ("damage", ["i", "i", "i", "i"]), ("frame", ["n:wl_callback"]),
                   ("set_opaque_region", ["o?:wl_region"]), ("set_input_region", ["o?:wl_region"]),
                   ("commit", []), ("set_buffer_transform", ["i"]), ("set_buffer_scale", ["i"]),
                   ("damage_buffer", ["i", "i", "i", "i"])],
    "xdg_wm_base": [("destroy", []), ("create_positioner", ["n:xdg_positioner"]),
                    ("get_xdg_surface", ["n:xdg_surface", "o:wl_surface"]), ("pong", ["u"])],
    "xdg_surface": [("destroy", []), ("get_toplevel", ["n:xdg_toplevel"]),
                    ("get_popup", ["n:xdg_popup", "o?:xdg_surface", "o:xdg_positioner"]),
                    ("set_window_geometry", ["i", "i", "i", "i"]), ("ack_configure", ["u"])],
    "xdg_toplevel": [("destroy", []), ("set_parent", ["o?:xdg_toplevel"]), ("set_title", ["s"]),
                     ("set_app_id", ["s"]), ("show_window_menu", ["o:wl_seat", "u", "i", "i"]),
                     ("move", ["o:wl_seat", "u"]), ("resize", ["o:wl_seat", "u", "u"]),
                     ("set_max_size", ["i", "i"]), ("set_min_size", ["i", "i"]),
                     ("set_maximized", []), ("unset_maximized", []),
                     ("set_fullscreen", ["o?:wl_output"]), ("unset_fullscreen", []),
                     ("set_minimized", [])],
}
# Minimum object version per request (default 1).
SINCE = {("wl_surface", "set_buffer_transform"): 2, ("wl_surface", "set_buffer_scale"): 3,
         ("wl_surface", "damage_buffer"): 4}


class Fail(Exception):
    pass


class ProtoError(Exception):
    def __init__(self, obj, code, msg):
        super().__init__(msg)
        self.obj, self.code, self.msg = obj, code, msg


class Obj:
    def __init__(self, oid, iface, version):
        self.id, self.iface, self.version = oid, iface, version


class Pool(Obj):
    def __init__(self, oid, version, fd, size):
        super().__init__(oid, "wl_shm_pool", version)
        self.fd, self.size = fd, size
        self.map = mmap.mmap(fd, size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)


class Buffer(Obj):
    def __init__(self, oid, version, pool, offset, w, h, stride, fmt):
        super().__init__(oid, "wl_buffer", version)
        self.pool, self.offset, self.w, self.h, self.stride, self.fmt = pool, offset, w, h, stride, fmt
        self.snap = None       # pixels at the commit that made it current
        self.surface = None    # surface holding it (committed, not released)
        self.alive = True

    def pixels(self):
        m, row = self.pool.map, 4 * self.w
        if self.stride == row:
            return m[self.offset:self.offset + row * self.h]
        return b"".join(m[self.offset + y * self.stride:self.offset + y * self.stride + row]
                        for y in range(self.h))


class Surface(Obj):
    def __init__(self, oid, version):
        super().__init__(oid, "wl_surface", version)
        self.pending_set = False
        self.pending = None
        self.frames = []
        self.current = None
        self.xdg = None


class XdgSurface(Obj):
    def __init__(self, oid, version, wm, surface):
        super().__init__(oid, "xdg_surface", version)
        self.wm, self.surface = wm, surface
        self.toplevel = None
        self.configures = []   # serials sent and not yet acked
        self.acked = False


def bgr0_digest(pixels):
    b = bytearray(pixels)
    b[3::4] = bytes(len(b) // 4)
    return hashlib.sha256(b).hexdigest()


class Peer:
    def __init__(self, log, view_pattern):
        self.log, self.view_pattern = log, view_pattern
        self.conn = None
        self.inbuf = bytearray()
        self.fds = []
        self.objs = {}
        self.serial = 0
        self.commits = self.releases = self.pongs = 0
        self.frames = {}           # (w, h, hex) -> first commit time
        self.pings = {}            # serial -> (xdg_wm_base id, time sent)
        self.last_ping = None
        self.configured = None     # time the first configure was acked
        self.log_fresh = False
        self.log_off = 0
        self.log_rest = b""
        self.lines = []            # pending (kind, w, h, hex, time read)
        self.scene_ok = self.view_ok = 0
        self.verdict = None        # time the "TESTS " line was read
        self.pattern_cache = {}
        self.objs[1] = Obj(1, "wl_display", 1)

    # Events
    def send(self, oid, opcode, payload=b""):
        self.conn.sendall(struct.pack("<II", oid, (8 + len(payload)) << 16 | opcode) + payload)

    @staticmethod
    def string(s):
        b = s.encode() + b"\0"
        return struct.pack("<I", len(b)) + b + bytes(-len(b) % 4)

    def next_serial(self):
        self.serial += 1
        return self.serial

    def delete_id(self, oid):
        del self.objs[oid]
        self.send(1, 1, struct.pack("<I", oid))

    # Input
    def receive(self):
        data, anc, flags, _ = self.conn.recvmsg(1 << 16, socket.CMSG_SPACE(MAX_FDS * 4))
        for level, kind, payload in anc:
            if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                fds = array.array("i")
                fds.frombytes(payload[:len(payload) - len(payload) % 4])
                self.fds.extend(fds)
        if flags & socket.MSG_CTRUNC:
            raise Fail("more than %d fds in one recvmsg (control data truncated)" % MAX_FDS)
        if not data:
            return False
        self.inbuf += data
        while len(self.inbuf) >= 8:
            oid, word = struct.unpack_from("<II", self.inbuf)
            size = word >> 16
            if size < 8 or size % 4:
                raise ProtoError(1, INVALID_METHOD, "message size %d on object %d" % (size, oid))
            if len(self.inbuf) < size:
                break
            payload = bytes(self.inbuf[8:size])
            del self.inbuf[:size]
            self.dispatch(oid, word & 0xffff, payload)
        return True

    def new_object(self, oid, cls_or_iface, version, *args):
        if not 2 <= oid < CLIENT_ID_END or oid in self.objs:
            raise ProtoError(1, INVALID_OBJECT, "invalid new id %d" % oid)
        obj = cls_or_iface(oid, version, *args) if isinstance(cls_or_iface, type) \
            else Obj(oid, cls_or_iface, version)
        self.objs[oid] = obj
        return obj

    def dispatch(self, oid, opcode, payload):
        obj = self.objs.get(oid)
        if obj is None:
            raise ProtoError(1, INVALID_OBJECT, "invalid object %d" % oid)
        reqs = REQUESTS[obj.iface]
        if opcode >= len(reqs):
            raise ProtoError(1, INVALID_METHOD, "invalid method %d, object %s@%d" % (opcode, obj.iface, oid))
        name, spec = reqs[opcode]
        if obj.version < SINCE.get((obj.iface, name), 1):
            raise ProtoError(1, INVALID_METHOD, "%s.%s needs version %d, object %s@%d has %d" % (
                obj.iface, name, SINCE[(obj.iface, name)], obj.iface, oid, obj.version))
        args = self.parse(obj, name, spec, payload)
        getattr(self, f"{obj.iface}_{name}")(obj, *args)

    def parse(self, obj, name, spec, p):
        where = "%s@%d.%s" % (obj.iface, obj.id, name)
        args, pos = [], 0

        def u32():
            nonlocal pos
            if pos + 4 > len(p):
                raise ProtoError(1, INVALID_METHOD, f"{where}: message too short")
            pos += 4
            return struct.unpack_from("<I", p, pos - 4)[0]

        def blob():
            nonlocal pos
            n = u32()
            end = pos + n + (-n % 4)
            if end > len(p):
                raise ProtoError(1, INVALID_METHOD, f"{where}: string or array past the message")
            b = p[pos:pos + n]
            pos = end
            return b

        def string():
            b = blob()
            if not b or b[-1] != 0:
                raise ProtoError(1, INVALID_METHOD, f"{where}: null or unterminated string")
            return b[:-1].decode("utf-8", "replace")

        for a in spec:
            kind, _, iface = a.partition(":")
            if kind in ("i", "f"):
                args.append(struct.unpack("<i", struct.pack("<I", u32()))[0])
            elif kind == "u":
                args.append(u32())
            elif kind == "s":
                args.append(string())
            elif kind == "a":
                args.append(blob())
            elif kind == "h":
                if not self.fds:
                    raise ProtoError(1, INVALID_METHOD, f"{where}: no fd received for it")
                args.append(self.fds.pop(0))
            elif kind == "n":
                args.append(u32())
            elif kind == "N":
                args.extend((string(), u32(), u32()))
            else:  # o, o?
                ref = u32()
                if ref == 0:
                    if kind != "o?":
                        raise ProtoError(1, INVALID_METHOD, f"{where}: null object")
                    args.append(None)
                    continue
                target = self.objs.get(ref)
                if target is None or target.iface != iface:
                    raise ProtoError(1, INVALID_OBJECT, "%s: object %d is not a live %s" % (where, ref, iface))
                args.append(target)
        if pos != len(p):
            raise ProtoError(1, INVALID_METHOD, "%s: %d trailing bytes" % (where, len(p) - pos))
        return args

    # wl_display, wl_registry
    def wl_display_sync(self, obj, cb):
        self.new_object(cb, "wl_callback", 1)
        self.send(cb, 0, struct.pack("<I", self.next_serial()))
        self.delete_id(cb)

    def wl_display_get_registry(self, obj, rid):
        self.new_object(rid, "wl_registry", 1)
        for name, (iface, version) in GLOBALS.items():
            self.send(rid, 0, struct.pack("<I", name) + self.string(iface) + struct.pack("<I", version))

    def wl_registry_bind(self, obj, name, iface, version, oid):
        g = GLOBALS.get(name)
        if g is None or g[0] != iface or not 1 <= version <= g[1]:
            raise ProtoError(1, INVALID_OBJECT, "invalid global %s v%d (name %d)" % (iface, version, name))
        self.new_object(oid, iface, version)
        if iface == "wl_shm":
            for fmt in (0, 1):
                self.send(oid, 0, struct.pack("<I", fmt))

    # wl_compositor, wl_region
    def wl_compositor_create_surface(self, obj, oid):
        self.new_object(oid, Surface, obj.version)

    def wl_compositor_create_region(self, obj, oid):
        self.new_object(oid, "wl_region", obj.version)

    def wl_region_destroy(self, obj):
        self.delete_id(obj.id)

    def wl_region_add(self, obj, x, y, w, h):
        pass

    def wl_region_subtract(self, obj, x, y, w, h):
        pass

    # wl_shm, wl_shm_pool, wl_buffer
    def wl_shm_create_pool(self, obj, oid, fd, size):
        # The pool keeps the fd for resize; it is closed on destroy.
        try:
            if size <= 0:
                raise ProtoError(obj.id, SHM_INVALID_STRIDE, "invalid pool size %d" % size)
            try:
                self.new_object(oid, Pool, obj.version, fd, size)
            except (OSError, ValueError) as e:
                raise ProtoError(obj.id, SHM_INVALID_FD, f"cannot map pool fd ({e})") from e
        except ProtoError:
            os.close(fd)
            raise

    def wl_shm_pool_create_buffer(self, pool, oid, offset, w, h, stride, fmt):
        if fmt not in (0, 1):
            raise ProtoError(pool.id, SHM_INVALID_FORMAT, f"invalid format {fmt:#x}")
        if w <= 0 or h <= 0 or offset < 0 or stride < 4 * w or offset + stride * h > pool.size:
            raise ProtoError(pool.id, SHM_INVALID_STRIDE, "invalid buffer offset %d %dx%d stride %d in a %d-byte pool"
                             % (offset, w, h, stride, pool.size))
        self.new_object(oid, Buffer, 1, pool, offset, w, h, stride, fmt)

    def wl_shm_pool_destroy(self, pool):
        os.close(pool.fd)
        self.delete_id(pool.id)

    def wl_shm_pool_resize(self, pool, size):
        if size < pool.size:
            raise ProtoError(pool.id, SHM_INVALID_STRIDE, "shrinking pool %d from %d to %d" % (pool.id, pool.size, size))
        try:
            pool.map = mmap.mmap(pool.fd, size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
        except (OSError, ValueError) as e:
            raise ProtoError(pool.id, SHM_INVALID_FD, f"cannot remap pool to {size} bytes ({e})") from e
        pool.size = size

    def wl_buffer_destroy(self, buf):
        if buf.surface is not None:
            self.check_held(buf)
            buf.surface.current = None
            buf.surface = None
        for s in self.objs.values():
            if isinstance(s, Surface) and s.pending is buf:
                s.pending = None
        buf.alive = False
        self.delete_id(buf.id)

    # wl_surface
    def check_held(self, buf):
        if buf.pixels() != buf.snap:
            raise Fail("client wrote buffer %d while the compositor held it" % buf.id)

    def release(self, buf):
        self.check_held(buf)
        buf.surface = None
        self.send(buf.id, 0)
        self.releases += 1

    def wl_surface_destroy(self, s):
        if s.current is not None:
            self.release(s.current)
            s.current = None
        self.delete_id(s.id)

    def wl_surface_attach(self, s, buf, x, y):
        s.pending_set, s.pending = True, buf

    def wl_surface_damage(self, s, x, y, w, h):
        pass

    def wl_surface_frame(self, s, cb):
        self.new_object(cb, "wl_callback", 1)
        s.frames.append(cb)

    def wl_surface_set_opaque_region(self, s, region):
        pass

    def wl_surface_set_input_region(self, s, region):
        pass

    def wl_surface_set_buffer_transform(self, s, t):
        pass

    def wl_surface_set_buffer_scale(self, s, scale):
        pass

    def wl_surface_damage_buffer(self, s, x, y, w, h):
        pass

    def wl_surface_commit(self, s):
        xs = s.xdg if s.xdg is not None and s.xdg.id in self.objs else None
        attaching = s.pending_set and s.pending is not None
        if xs is not None:
            if xs.toplevel is None:
                raise ProtoError(xs.id, XS_NOT_CONSTRUCTED, "commit of xdg_surface %d without a role" % xs.id)
            if not xs.configures and not xs.acked:
                if attaching:
                    raise ProtoError(xs.id, XS_UNCONFIGURED_BUFFER,
                                     "buffer committed before the first configure")
                serial = self.next_serial()
                xs.configures.append(serial)
                self.send(xs.toplevel.id, 0, struct.pack("<iiI", 0, 0, 0))
                self.send(xs.id, 0, struct.pack("<I", serial))
            elif attaching and not xs.acked:
                raise ProtoError(xs.id, XS_UNCONFIGURED_BUFFER,
                                 "buffer committed before the configure was acked")
        if s.pending_set:
            new, prev = s.pending, s.current
            if new is not None:
                if new is prev:
                    self.check_held(new)
                new.snap = new.pixels()
                new.surface = s
                key = (new.w, new.h, bgr0_digest(new.snap))
                self.frames.setdefault(key, time.monotonic())
                self.commits += 1
            if prev is not None and prev is not new:
                self.release(prev)
            s.current = new
        s.pending_set, s.pending = False, None
        ms = int(time.monotonic() * 1000) & 0xffffffff
        for cb in s.frames:
            self.send(cb, 0, struct.pack("<I", ms))
            self.delete_id(cb)
        s.frames = []

    # xdg_wm_base, xdg_surface, xdg_toplevel
    def xdg_wm_base_destroy(self, wm):
        self.delete_id(wm.id)

    def xdg_wm_base_create_positioner(self, wm, oid):
        raise ProtoError(1, IMPLEMENTATION, "xdg_positioner is not supported by this compositor")

    def xdg_wm_base_get_xdg_surface(self, wm, oid, surface):
        if surface.xdg is not None and surface.xdg.id in self.objs:
            raise ProtoError(1, IMPLEMENTATION, "wl_surface %d already has an xdg_surface" % surface.id)
        surface.xdg = self.new_object(oid, XdgSurface, wm.version, wm, surface)

    def xdg_wm_base_pong(self, wm, serial):
        if serial not in self.pings:
            raise ProtoError(1, IMPLEMENTATION, "pong %d answers no ping" % serial)
        for s in [s for s in self.pings if s <= serial]:
            del self.pings[s]
        self.pongs += 1

    def xdg_surface_destroy(self, xs):
        self.delete_id(xs.id)

    def xdg_surface_get_toplevel(self, xs, oid):
        if xs.toplevel is not None:
            raise ProtoError(xs.id, XS_ALREADY_CONSTRUCTED, "xdg_surface %d already has a role" % xs.id)
        xs.toplevel = self.new_object(oid, "xdg_toplevel", xs.version)

    def xdg_surface_get_popup(self, xs, oid, parent, positioner):
        raise ProtoError(1, IMPLEMENTATION, "xdg_popup is not supported by this compositor")

    def xdg_surface_set_window_geometry(self, xs, x, y, w, h):
        pass

    def xdg_surface_ack_configure(self, xs, serial):
        if serial not in xs.configures:
            raise ProtoError(xs.id, XS_INVALID_SERIAL, "ack_configure %d acks no configure" % serial)
        del xs.configures[:xs.configures.index(serial) + 1]
        xs.acked = True
        if self.configured is None:
            self.configured = time.monotonic()

    def xdg_toplevel_destroy(self, t):
        self.delete_id(t.id)

    def _toplevel_accept(self, t, *args):
        pass

    xdg_toplevel_set_parent = xdg_toplevel_set_title = xdg_toplevel_set_app_id = _toplevel_accept
    xdg_toplevel_show_window_menu = xdg_toplevel_move = xdg_toplevel_resize = _toplevel_accept
    xdg_toplevel_set_max_size = xdg_toplevel_set_min_size = _toplevel_accept
    xdg_toplevel_set_maximized = xdg_toplevel_unset_maximized = _toplevel_accept
    xdg_toplevel_set_fullscreen = xdg_toplevel_unset_fullscreen = _toplevel_accept
    xdg_toplevel_set_minimized = _toplevel_accept

    # Pings
    def ping(self, now):
        if self.configured is None:
            return
        if self.pings:
            oldest = min(t for _, t in self.pings.values())
            if now - oldest > PONG_LIMIT:
                raise Fail("no pong for %.1f s" % (now - oldest))
        if self.last_ping is None or now - self.last_ping >= PING_PERIOD:
            wm = next((o for o in self.objs.values() if o.iface == "xdg_wm_base"), None)
            if wm is not None:
                serial = self.next_serial()
                self.pings[serial] = (wm.id, now)
                self.send(wm.id, 0, struct.pack("<I", serial))
                self.last_ping = now

    # Boot log
    def follow_log(self, now):
        try:
            with open(self.log, "rb") as f:
                f.seek(self.log_off)
                data = f.read()
        except FileNotFoundError:
            return
        self.log_off += len(data)
        *lines, self.log_rest = (self.log_rest + data).split(b"\n")
        for raw in lines:
            line = raw.rstrip(b"\r")
            if line.startswith(b"TESTS ") and self.verdict is None:
                self.verdict = now
            for kind, rx in (("scene", SCENE), ("view", VIEW)):
                m = rx.search(line)
                if m:
                    w, h, hexd = int(m[1]), int(m[2]), m[3].decode()
                    if kind == "view" and self.view_pattern is not None:
                        key = (w, h)
                        if key not in self.pattern_cache:
                            self.pattern_cache[key] = view_pattern_digest(w, h, *self.view_pattern)
                        if hexd != self.pattern_cache[key]:
                            raise Fail("view %dx%d sha256 %s is not the %dx%d pattern frame's %s"
                                       % (w, h, hexd, *self.view_pattern, self.pattern_cache[key]))
                    self.lines.append((kind, w, h, hexd, now))

    def match_lines(self, now, final):
        keep = []
        for kind, w, h, hexd, t in self.lines:
            if (w, h, hexd) in self.frames:
                if kind == "scene":
                    self.scene_ok += 1
                else:
                    self.view_ok += 1
            elif final or now - t > LINE_GRACE:
                raise Fail("%s %dx%d sha256 %s matches no committed frame" % (kind, w, h, hexd))
            else:
                keep.append((kind, w, h, hexd, t))
        self.lines = keep

    def finish(self):
        for o in self.objs.values():
            if isinstance(o, Buffer) and o.surface is not None:
                self.check_held(o)
        if not self.scene_ok:
            raise Fail("no scene line matched a committed frame")
        if self.view_pattern is not None and not self.view_ok:
            raise Fail("no view line matched a committed frame")
        if not self.pongs:
            raise Fail("no pong")
        return "wayland_peer: commits %d, releases %d, pongs %d, scene ok%s" % (
            self.commits, self.releases, self.pongs, ", view ok" if self.view_ok else "")

    def run(self, path):
        lst = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        lst.bind(path)
        lst.listen(1)
        try:
            # The verify driver truncates the log before QEMU starts: an
            # empty or missing log already holds this boot.
            self.log_fresh = not os.path.exists(self.log) or os.path.getsize(self.log) == 0
            ready(path)
            start = next_log = time.monotonic()
            while True:
                now = time.monotonic()
                if self.conn is None:
                    r, _, _ = select.select([lst], [], [], 0.05)
                    if r:
                        self.conn, _ = lst.accept()
                        if not self.log_fresh:
                            self.log_fresh, self.log_off, self.log_rest = True, 0, b""
                    elif self.verdict is not None:
                        raise Fail("the guest ended its tests without connecting")
                    elif now - start > CONNECT_LIMIT:
                        raise Fail("no client within %d s" % CONNECT_LIMIT)
                else:
                    # A reset is how the client's end looks when it closes
                    # with our pings unread (QEMU exiting): a disconnect.
                    try:
                        r, _, _ = select.select([self.conn], [], [], 0.05)
                        if r and not self.receive():
                            break
                    except ConnectionResetError:
                        break
                now = time.monotonic()
                if self.log_fresh and now >= next_log:
                    self.follow_log(now)
                    next_log = now + LOG_PERIOD
                if self.conn is not None:
                    self.match_lines(now, False)
                    try:
                        self.ping(now)
                    except (BrokenPipeError, ConnectionResetError):
                        break
                    if self.verdict is not None and now - self.verdict > VERDICT_LINGER:
                        break
            self.follow_log(time.monotonic())
            self.match_lines(time.monotonic(), True)
            return self.finish()
        except ProtoError as e:
            if self.conn is not None:
                try:
                    self.send(1, 0, struct.pack("<II", e.obj, e.code) + self.string(e.msg))
                except OSError:
                    pass
            raise Fail(f"protocol error on object {e.obj} code {e.code}: {e.msg}") from e
        except (BrokenPipeError, ConnectionResetError) as e:
            raise Fail(f"client connection lost: {e}") from e
        finally:
            if self.conn is not None:
                self.conn.close()
            lst.close()
            for fd in self.fds:
                os.close(fd)
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass


def main():
    argv = sys.argv[1:]
    pattern = None
    if "--view-pattern" in argv:
        i = argv.index("--view-pattern")
        pattern = tuple(int(v) for v in argv[i + 1].split("x"))
        del argv[i:i + 2]
    if len(argv) != 2:
        print("usage: wayland_peer.py SOCKET BOOT_LOG [--view-pattern WxH]")
        return 2
    try:
        print(Peer(argv[1], pattern).run(argv[0]), flush=True)
        return 0
    except Fail as e:
        print(f"wayland_peer: FAIL {e}", flush=True)
        return 1


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(main())
