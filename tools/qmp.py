"""QEMU Machine Protocol client for the verify helpers (library).

Design: one reader thread owns the socket's receive side.  It parses each
JSON line and routes command replies to a queue (QMP answers commands in
order, one at a time) and asynchronous events to a list guarded by a
condition variable, so a caller can issue commands while events keep
arriving and can wait for an event without losing any that came earlier.
End of stream (QEMU exited) or a reply that is not JSON (QEMU killed in
the middle of a line) marks the connection closed and wakes every waiter.
Commands of several threads are serialised (one in flight: QMP answers in
order).  All timeouts use time.monotonic().  Each call is O(reply size);
wait_event scans the recorded events, O(events).

  q = Qmp(path, timeout)        connect (retrying until the socket appears,
                                at most `timeout` s), read the greeting
                                (within the same deadline), negotiate
                                capabilities
  q.call(execute, **arguments)  run a command; its "return" value, or
                                QmpError for an "error" reply or a closed
                                connection
  q.events()                    every event received so far (a copy)
  q.wait_event(name, timeout, **data)
                                the first event `name` whose data contains
                                every given key/value, or None after
                                `timeout` s or when QEMU exits
  q.closed()                    True once QEMU closed the connection
  q.wait_closed(timeout=None)   blocks until QEMU closes the connection
                                (or `timeout` s pass); q.closed()
  q.follow_log(path)            lines of a growing serial log (stripped),
                                until QEMU has closed the connection and
                                the file has been read to its end
"""
import json
import queue
import socket
import threading
import time


class QmpError(RuntimeError):
    pass


class Qmp:
    def __init__(self, path, timeout):
        deadline = time.monotonic() + timeout
        while True:
            s = socket.socket(socket.AF_UNIX)
            try:
                s.connect(path)
                break
            except OSError:
                s.close()
                if time.monotonic() > deadline:
                    raise QmpError(f"no QMP socket at {path} after {timeout} s") from None
                time.sleep(0.05)
        self.sock = s
        self._file = s.makefile("r", encoding="utf-8")
        self._replies: queue.Queue[dict | None] = queue.Queue()
        self._events: list[dict] = []
        self._cond = threading.Condition()
        self._call_lock = threading.Lock()
        self._closed = False
        s.settimeout(max(0.1, deadline - time.monotonic()))
        try:
            greeting = self._file.readline()
            json.loads(greeting)
        except (OSError, ValueError) as e:
            s.close()
            raise QmpError(f"QMP socket {path}: no greeting ({e or 'closed'})") from e
        s.settimeout(None)
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()
        self.call("qmp_capabilities")

    def _pump(self):
        try:
            for line in self._file:
                msg = json.loads(line)
                if "event" in msg:
                    with self._cond:
                        self._events.append(msg)
                        self._cond.notify_all()
                else:
                    self._replies.put(msg)
        except (OSError, ValueError):
            pass
        finally:
            with self._cond:
                self._closed = True
                self._cond.notify_all()
            self._replies.put(None)

    def call(self, execute, **arguments):
        msg = {"execute": execute}
        if arguments:
            msg["arguments"] = arguments
        with self._call_lock:
            try:
                self.sock.sendall((json.dumps(msg) + "\n").encode())
            except OSError as e:
                raise QmpError(f"{execute}: {e}") from e
            reply = self._replies.get()
        if reply is None:
            self._replies.put(None)
            raise QmpError(f"{execute}: QMP connection closed")
        if "error" in reply:
            raise QmpError(f"{execute}: {reply['error']}")
        return reply["return"]

    def events(self):
        with self._cond:
            return list(self._events)

    def closed(self):
        with self._cond:
            return self._closed

    def wait_closed(self, timeout=None):
        with self._cond:
            self._cond.wait_for(lambda: self._closed, timeout)
            return self._closed

    def wait_event(self, name, timeout, **data):
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                for ev in self._events:
                    d = ev.get("data", {})
                    if ev["event"] == name and all(d.get(k) == v for k, v in data.items()):
                        return ev
                left = deadline - time.monotonic()
                if left <= 0 or self._closed:
                    return None
                self._cond.wait(left)

    def follow_log(self, path):
        with open(path, "rb") as log:
            part = b""
            while True:
                part += log.readline()
                if part.endswith(b"\n"):
                    yield part.decode(errors="replace").strip()
                    part = b""
                    continue
                if self.closed():
                    for tail in (part + log.read()).splitlines():
                        yield tail.decode(errors="replace").strip()
                    return
                with self._cond:
                    self._cond.wait(0.05)
