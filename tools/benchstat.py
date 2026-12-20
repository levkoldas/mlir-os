#!/usr/bin/env python3
"""Host counters and guest metrics of tools/bench.sh (library and CLI).

watch PGID QMP_SOCKET OUT
    Run by tools/lib.sh boot (R0_HOSTSTAT set) beside one QEMU boot: finds
    QEMU in process group PGID and, every 0.2 s until QEMU exits or SIGTERM
    arrives, writes OUT (JSON, replaced atomically) with
      threads  per QEMU thread (tid): comm, run_ns and wait_ns (the first
               two fields of /proc/PID/task/TID/schedstat: time on a host
               CPU and time runnable but waiting for one -- a vCPU thread's
               wait is the guest's steal), timeslices, and the voluntary /
               nonvoluntary context switches of .../status; threads that
               exited keep their last values
      kvm      VM-exit counters from the first source that works:
               perf (a `perf stat -e kvm:kvm_exit,kvm:kvm_userspace_exit -p
               QEMU` beside the run; needs kernel.perf_event_paranoid <= -1
               or CAP_PERFMON for tracepoints), debugfs (the VM's directory
               /sys/kernel/debug/kvm/<pid>-<fd>/: exits, halt_exits,
               io_exits, ... summed over vCPUs by KVM), qmp (QMP query-stats
               of every vCPU: KVM's binary statistics, Linux 5.14+ /
               QEMU 7.1+, summed over vCPUs); "unavailable" lists each
               source's reason
    The final values are those of the last snapshot (at most 0.2 s before
    QEMU's exit; counters of a fresh VM start at 0, so they cover the
    whole boot).  Cost per snapshot: O(threads) small /proc reads and one
    QMP round trip.
metrics CASE RUN DIR
    One JSON line {"case", "run", "metrics", "guest", "kvm_sources",
    "kvm_unavailable"} for measured run RUN whose logs (serial
    logs, helper log, *.hoststat, *.argv) are in DIR: guest-printed rates
    (GUEST_METRICS below), the guest scheduler's steal counters ("sched:"
    lines of guest/test/runner.mlir), the run's wall time (DIR/wall_s) and
    the host counters summed over the run's boots.
report RESULTS
    RESULTS holds one JSON object per line: {"topology": ...} once and one
    `metrics` line per measured run.  Prints a human table (median / min /
    max per case and metric, counter availability), then the topology line
    and one JSON line per case and metric: {"case", "metric", "unit", "n",
    "median", "min", "max", "values"}.  O(runs log runs) per metric.
topology DISK_MODE RESULTS
    Prints the host report and starts RESULTS with the line {"topology":
    {...}}: CPU model, sockets, cores, threads per core, NUMA nodes (CPU
    lists), kernel, QEMU version, accelerator (/dev/kvm access),
    perf_event_paranoid and DISK_MODE (tools/lib.sh disk_mode).
"""
import itertools
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qmp import Qmp, QmpError

KVM_KEYS = ("exits", "halt_exits", "io_exits", "mmio_exits", "irq_exits",
            "irq_window_exits", "nmi_window_exits", "request_irq_exits",
            "signal_exits", "halt_wakeup", "halt_successful_poll",
            "halt_attempted_poll", "halt_poll_fail_ns", "halt_poll_success_ns")


# -- watch --------------------------------------------------------------------

def qemu_pid(pgid, deadline):
    """The QEMU process of process group pgid: the group leader (boot's
    wrapper) itself or one of its children (/proc/PID/task/TID/children)."""
    while time.monotonic() < deadline:
        try:
            with open("/proc/%d/task/%d/children" % (pgid, pgid)) as f:
                cands = [pgid] + [int(x) for x in f.read().split()]
        except OSError:
            return None
        for p in cands:
            try:
                with open("/proc/%d/comm" % p) as f:
                    if f.read().startswith("qemu"):
                        return p
            except OSError:
                continue
        time.sleep(0.02)
    return None


def thread_counters(pid, threads):
    """Updates threads[tid] from /proc; False once QEMU is gone."""
    try:
        tids = os.listdir("/proc/%d/task" % pid)
    except OSError:
        return False
    for tid in tids:
        base = "/proc/%d/task/%s/" % (pid, tid)
        try:
            with open(base + "comm") as f:
                comm = f.read().strip()
            with open(base + "schedstat") as f:
                run_ns, wait_ns, slices = (int(x) for x in f.read().split())
            vol = invol = 0
            with open(base + "status") as f:
                for line in f:
                    if line.startswith("voluntary_ctxt_switches:"):
                        vol = int(line.split()[1])
                    elif line.startswith("nonvoluntary_ctxt_switches:"):
                        invol = int(line.split()[1])
        except (OSError, ValueError):
            continue
        threads[tid] = {"comm": comm, "run_ns": run_ns, "wait_ns": wait_ns,
                        "slices": slices, "vol": vol, "invol": invol}
    return True


class PerfSource:
    """perf stat counting the KVM exit tracepoints of one QEMU process."""
    name = "perf"

    def __init__(self, pid, out):
        self.out = out + ".perf"
        self.proc = subprocess.Popen(
            ["perf", "stat", "-x", ",", "-o", self.out, "-e",
             "kvm:kvm_exit,kvm:kvm_userspace_exit", "-p", str(pid)],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        # A refusal (permissions, no tracepoint) ends perf at once.
        try:
            _, err = self.proc.communicate(timeout=0.5)
        except subprocess.TimeoutExpired:
            return
        # perf's diagnosis (e.g. "can't access trace events ... No
        # permissions to read /sys/kernel/tracing/events/kvm/kvm_exit")
        # up to its usage text.
        lines = []
        for l in (err or "").splitlines():
            if l.startswith(("Run 'perf list'", " Usage:")):
                break
            if l.strip():
                lines.append(" ".join(l.split()))
        raise RuntimeError("; ".join(lines) or "perf stat exited with status %d" % self.proc.returncode)

    def finish(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
        self.proc.wait(timeout=10)
        counts = {}
        with open(self.out) as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) >= 3 and parts[2].startswith("kvm:"):
                    if not parts[0].isdigit():
                        raise RuntimeError(f"perf could not count {parts[2]}: {parts[0]}")
                    key = {"kvm:kvm_exit": "exits", "kvm:kvm_userspace_exit": "userspace_exits"}[parts[2]]
                    counts[key] = int(parts[0])
        return counts


def debugfs_dir(pid):
    root = "/sys/kernel/debug/kvm"
    names = os.listdir(root)  # PermissionError: not readable
    for n in names:
        if n.startswith("%d-" % pid):
            return os.path.join(root, n)
    raise RuntimeError("no %s/%d-* directory" % (root, pid))


def debugfs_counters(path):
    counts = {}
    for k in KVM_KEYS:
        try:
            with open(os.path.join(path, k)) as f:
                counts[k] = int(f.read())
        except FileNotFoundError:
            continue
    return counts


def qmp_counters(q):
    """KVM statistics of every vCPU (query-stats), summed per name."""
    counts = {}
    # One {"provider", "qom-path", "stats"} entry per vCPU.
    for vcpu in q.call("query-stats", target="vcpu", providers=[{"provider": "kvm"}]):
        for s in vcpu["stats"]:
            if s["name"] in KVM_KEYS:
                counts[s["name"]] = counts.get(s["name"], 0) + s["value"]
    return counts


def watch(pgid, sock, out):
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    pid = qemu_pid(pgid, time.monotonic() + 30)
    snap = {"pid": pid, "threads": {}, "kvm": {"source": None, "counters": {}, "unavailable": {}}}

    def write():
        tmp = out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(snap, f)
        os.replace(tmp, out)

    if pid is None:
        snap["error"] = "no QEMU process in process group %d" % pgid
        write()
        return 1
    kvm = snap["kvm"]
    perf = q = dbg = None
    try:
        perf = PerfSource(pid, out)
        kvm["source"] = "perf stat kvm:kvm_exit"
    except (OSError, RuntimeError) as e:
        kvm["unavailable"]["perf"] = str(e)
    if perf is None:
        try:
            dbg = debugfs_dir(pid)
            kvm["source"] = "debugfs " + dbg
        except (OSError, RuntimeError) as e:
            kvm["unavailable"]["debugfs"] = "{}: {}".format("/sys/kernel/debug/kvm", e.strerror if isinstance(e, OSError) else e)
    if perf is None and dbg is None:
        try:
            q = Qmp(sock, 30)
            qmp_counters(q)
            kvm["source"] = "qmp query-stats (KVM binary stats)"
        except (OSError, QmpError) as e:
            kvm["unavailable"]["qmp"] = str(e)
            q = None
    snapshots = 0
    while not stop:
        alive = thread_counters(pid, snap["threads"])
        if not alive:
            break
        snapshots += 1
        try:
            if dbg:
                kvm["counters"] = debugfs_counters(dbg)
            elif q and not q.closed():
                kvm["counters"] = qmp_counters(q)
        except (OSError, QmpError):
            # QEMU is exiting: keep the previous snapshot.
            pass
        write()
        time.sleep(0.2)
    if not snapshots and not thread_counters(pid, snap["threads"]):
        snap["error"] = "QEMU exited before the first snapshot"
    if perf:
        kvm["counters"] = perf.finish()
    write()
    return 0


# -- metrics ------------------------------------------------------------------

# (regex, ((metric, unit), ...) for its groups) over every serial and
# helper log of a run: tcp_host_test.mlir / tools/tcp_peer.py bulk,
# dma_test.mlir, zstd_test.mlir.
GUEST_METRICS = (
    (re.compile(r"^tcp: bulk sha256 \S+ bytes \d+ ms \d+ MiB/s (\d+)$"),
     (("tcp_tx_guest", "MiB/s"),)),
    (re.compile(r"^tcp_peer: bulk ok .*, host [\d.]+ s ([\d.]+) MiB/s, guest sender .*"
                r", guest receiver [\d.]+ s ([\d.]+) MiB/s$"),
     (("tcp_tx_host", "MiB/s"), ("tcp_rx_guest", "MiB/s"))),
    (re.compile(r"^dma perf: blk translated \d+ 64KiB read MiB/s (\d+) 4KiB read IOPS (\d+)"
                r" 4KiB random read IOPS (\d+)"),
     (("blk_seq_read", "MiB/s"), ("blk_read", "IOPS"), ("blk_rand_read", "IOPS"))),
    (re.compile(r"^zstd_decode: .* (\d+) MB/s$"), (("zstd_decode", "MB/s"),)),
)
SCHED = re.compile(r"^sched: cpu (\d+) steals (\d+) stolen (\d+) failed (\d+) steal_ns (\d+|-)$")


def run_metrics(d):
    m = {}

    def add(name, unit, value):
        m.setdefault(name, {"unit": unit, "value": 0})
        m[name]["value"] += value

    files = sorted(os.listdir(d))
    logs = [f for f in files if f.endswith((".log", ".helper"))]
    for f in logs:
        with open(os.path.join(d, f), "rb") as fh:
            for raw in fh:
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                for rx, names in GUEST_METRICS:
                    hit = rx.match(line)
                    if hit:
                        for g, (name, unit) in enumerate(names, 1):
                            m[name] = {"unit": unit, "value": float(hit.group(g))}
                hit = SCHED.match(line)
                if hit:
                    add("guest_steals", "count", int(hit.group(2)))
                    add("guest_steal_fails", "count", int(hit.group(4)))
                    if hit.group(5) != "-":
                        add("guest_host_steal", "ms", int(hit.group(5)) / 1e6)
    with open(os.path.join(d, "wall_s")) as fh:
        m["wall"] = {"unit": "s", "value": float(fh.read())}
    sources, unavailable = set(), {}
    for f in files:
        if not f.endswith(".hoststat"):
            continue
        with open(os.path.join(d, f)) as fh:
            snap = json.load(fh)
        if "error" in snap:
            raise RuntimeError("{}: {}".format(f, snap["error"]))
        for t in snap["threads"].values():
            kind = "vcpu" if re.match(r"CPU \d+/KVM$", t["comm"]) else "other"
            add(f"host_{kind}_run", "ms", t["run_ns"] / 1e6)
            add(f"host_{kind}_wait", "ms", t["wait_ns"] / 1e6)
            add(f"host_{kind}_invol_switches", "count", t["invol"])
            add(f"host_{kind}_vol_switches", "count", t["vol"])
        kvm = snap["kvm"]
        if kvm["source"]:
            sources.add(kvm["source"].split(" /")[0])
            for k, v in kvm["counters"].items():
                add("kvm_" + k, "count", v)
        else:
            unavailable.update(kvm["unavailable"])
    argv = [f for f in files if f.endswith(".argv")]
    guest = guest_config(os.path.join(d, argv[0])) if argv else {}
    return {"metrics": m, "kvm_sources": sorted(sources), "kvm_unavailable": unavailable,
            "guest": guest}


def guest_config(path):
    """vCPUs, memory, accelerator, disks and network backends of a boot."""
    with open(path) as f:
        argv = f.read().splitlines()
    opts = {}
    disks, nets = [], []
    for flag, val in itertools.pairwise(argv):
        if flag in ("-smp", "-m", "-machine", "-cpu"):
            opts[flag[1:]] = val
        elif flag == "-drive" and "file=" in val:
            kv = dict(p.split("=", 1) for p in val.split(",") if "=" in p)
            disks.append("{} cache={} aio={}".format(kv.get("id"), kv.get("cache", "default"), kv.get("aio", "default")))
        elif flag == "-blockdev" and "driver=file" in val:
            kv = dict(p.split("=", 1) for p in val.split(",") if "=" in p)
            disks.append("{} cache.direct={} aio={}".format(kv.get("node-name"), kv.get("cache.direct", "off"), kv.get("aio", "default")))
        elif flag == "-netdev":
            kind = val.split(",")[0]
            kv = dict(p.split("=", 1) for p in val.split(",")[1:] if "=" in p)
            nets.append(kind + ("+vhost-net" if kv.get("vhost") == "on" else ""))
    accel = re.search(r"accel=(\w+)", opts.get("machine", ""))
    return {"vcpus": opts.get("smp"), "memory": opts.get("m"), "cpu": opts.get("cpu"),
            "accel": accel.group(1) if accel else "default", "disks": disks or ["none"],
            "netdevs": nets or ["none"]}


# -- report -------------------------------------------------------------------

def report(path):
    topo, runs = None, []
    with open(path) as f:
        for line in f:
            o = json.loads(line)
            if "topology" in o:
                topo = o["topology"]
            else:
                runs.append(o)
    cases = []
    for r in runs:
        if r["case"] not in cases:
            cases.append(r["case"])
    out = []
    print("== results (measured runs; median [min .. max]) ==")
    for c in cases:
        rs = [r for r in runs if r["case"] == c]
        print("case %s: %d runs" % (c, len(rs)))
        g = rs[0]["guest"]
        if g:
            print("  guest: {} vCPUs, memory {}, cpu {}, accel {}; disks: {}; netdevs: {}".format(
                g["vcpus"], g["memory"], g["cpu"], g["accel"], "; ".join(g["disks"]), ", ".join(g["netdevs"])))
        names = []
        for r in rs:
            for k in r["metrics"]:
                if k not in names:
                    names.append(k)
        print("  %-30s %-7s %14s %14s %14s  %s" % ("metric", "unit", "median", "min", "max", "per run"))
        for k in names:
            vals = [r["metrics"][k]["value"] for r in rs if k in r["metrics"]]
            unit = next(r["metrics"][k]["unit"] for r in rs if k in r["metrics"])
            med, lo, hi = statistics.median(vals), min(vals), max(vals)
            print("  %-30s %-7s %14.6g %14.6g %14.6g  %s" % (
                k, unit, med, lo, hi, " ".join(f"{v:.6g}" for v in vals)))
            out.append({"case": c, "metric": k, "unit": unit, "n": len(vals),
                        "median": med, "min": lo, "max": hi, "values": vals})
        srcs = sorted({s for r in rs for s in r["kvm_sources"]})
        print("  VM exits: %s" % (", ".join(srcs) if srcs else "unavailable"))
        unav = {}
        for r in rs:
            unav.update(r["kvm_unavailable"])
        for k, v in sorted(unav.items()):
            print(f"    {k} not used: {v}")
    print(json.dumps({"topology": topo}, sort_keys=True))
    for o in out:
        print(json.dumps(o, sort_keys=True))


# -- topology -----------------------------------------------------------------

def read(path):
    with open(path) as f:
        return f.read().strip()


def topology(disk_mode):
    """Host topology from sysfs: sockets, cores (sets of SMT siblings, so a
    hybrid CPU's single-threaded cores count right), core types."""
    base = "/sys/devices/system/cpu"
    cpus = sorted(int(n[3:]) for n in os.listdir(base) if re.match(r"cpu\d+$", n)
                  and os.path.exists(f"{base}/{n}/topology"))
    packages, cores = set(), {}
    for c in cpus:
        t = "%s/cpu%d/topology/" % (base, c)
        packages.add(read(t + "physical_package_id"))
        cores[read(t + "core_cpus_list")] = len(cores)
    smt = Counter(len(cpu_list(k)) for k in cores)
    types = {}
    for kind in ("cpu_core", "cpu_atom"):
        p = f"/sys/devices/{kind}/cpus"
        if os.path.exists(p):
            types[kind] = read(p)
    with open("/proc/cpuinfo") as f:
        model = next((l.split(":", 1)[1].strip() for l in f if l.startswith("model name")), "?")
    nodes = {}
    nbase = "/sys/devices/system/node"
    for n in sorted(os.listdir(nbase)):
        if re.match(r"node\d+$", n):
            nodes[n] = read(os.path.join(nbase, n, "cpulist"))
    qemu = os.environ.get("QEMU", "qemu-system-x86_64")
    ver = subprocess.run([qemu, "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    return {
        "cpu_model": model,
        "cpus": len(cpus),
        "sockets": len(packages),
        "cores": len(cores),
        "smt": {str(k): v for k, v in sorted(smt.items())},
        "core_types": types,
        "numa_nodes": nodes,
        "kernel": os.uname().release,
        "qemu": ver,
        "accel": "kvm" if os.access("/dev/kvm", os.R_OK | os.W_OK) else "none (/dev/kvm not read-write)",
        "perf_event_paranoid": int(read("/proc/sys/kernel/perf_event_paranoid")),
        "disk_mode": disk_mode,
    }


def cpu_list(s):
    """The CPUs of a sysfs list such as 0-3,8."""
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def main():
    cmd = sys.argv[1:2]
    if cmd == ["watch"] and len(sys.argv) == 5:
        return watch(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    if cmd == ["metrics"] and len(sys.argv) == 5:
        line = {"case": sys.argv[2], "run": int(sys.argv[3])}
        line.update(run_metrics(sys.argv[4]))
        print(json.dumps(line, sort_keys=True))
        return 0
    if cmd == ["report"] and len(sys.argv) == 3:
        report(sys.argv[2])
        return 0
    if cmd == ["topology"] and len(sys.argv) == 4:
        t = topology(sys.argv[2])
        with open(sys.argv[3], "w") as f:
            f.write(json.dumps({"topology": t}, sort_keys=True) + "\n")
        print("== host topology and backends ==")
        print("cpu:      %s, %d CPUs, %d socket(s), %d cores (%s)%s" % (
            t["cpu_model"], t["cpus"], t["sockets"], t["cores"],
            ", ".join("%d with %s thread(s)" % (v, k) for k, v in t["smt"].items()),
            "".join("; {} cpus {}".format(*kv) for kv in sorted(t["core_types"].items()))))
        print("numa:     {}".format(", ".join("{} cpus {}".format(*kv) for kv in sorted(t["numa_nodes"].items()))))
        print("kernel:   %s; %s; accel %s; perf_event_paranoid %d" % (
            t["kernel"], t["qemu"], t["accel"], t["perf_event_paranoid"]))
        print("disks:    {}".format(t["disk_mode"]))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(main())
