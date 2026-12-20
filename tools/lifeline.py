"""Ties a verify helper's life to its parent's (library).

Design: tools/verify.sh tears every case down itself (tools/check_no_leaks.sh
--kill on the case's R0_VERIFY_CASE tag); this is the second line for the
paths no teardown runs on (the shell that started the helper killed with
SIGKILL): a helper calling bind_to_parent() gets `sig` from the kernel as
soon as its parent dies (prctl PR_SET_PDEATHSIG, Linux), so it never
outlives the run as an orphan.  Every tools/*.py the harness starts calls
it first thing in its __main__ block; the vhost-user back-ends get the same
prctl from tools/lib.sh start_vhost (setpriv --pdeathsig), which also covers
the non-Python ones.

  bind_to_parent(sig=signal.SIGTERM)
      arms PR_SET_PDEATHSIG with `sig` and, when the parent already died
      before that (the process was reparented: the parent pid changed, or
      under verify.sh the new parent does not carry this run's
      R0_VERIFY_RUN), delivers `sig` to itself at once.  SIGTERM, so
      helpers with a SIGTERM handler (tools/tap_relay.py prints its
      verdict) still run it.

The death signal fires when the thread that forked this process exits;
every launcher of these helpers is a shell or a Python thread blocked on
the child (subprocess.run / Popen.communicate), so that is the parent's
own lifetime.  Cost: one prctl and, under verify.sh, one read of the
parent's /proc environ.
"""
import ctypes
import os
import signal

PR_SET_PDEATHSIG = 1


def _parent_in_run(ppid):
    run = os.environ.get("R0_VERIFY_RUN")
    if run is None:
        return True
    try:
        with open("/proc/%d/environ" % ppid, "rb") as f:
            env = f.read().split(b"\0")
    except OSError:
        return False
    return ("R0_VERIFY_RUN=" + run).encode() in env


def bind_to_parent(sig=signal.SIGTERM):
    ppid = os.getppid()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_PDEATHSIG, int(sig), 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, "prctl(PR_SET_PDEATHSIG): " + os.strerror(err))
    if os.getppid() != ppid or not _parent_in_run(ppid):
        os.kill(os.getpid(), sig)
