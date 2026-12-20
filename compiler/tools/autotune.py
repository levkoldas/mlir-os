#!/usr/bin/env python3
"""Empirical autotuning of the Transform schedules' tile sizes.

  autotune.py instantiate SCHEDULE TUNED -o OUT
      SCHEDULE with every `tile_sizes [...] // tune: N1 N2 ...` list
      rewritten from TUNED ("NAME=value" lines; `_` marks a fixed
      position).  build.sh lowers modules that name the schedule with the
      instance.
  autotune.py search NAME [-o compiler/transforms/NAME.tuned]
                         [--threads T] [--cpus LIST] [--jobs J]
      Searches the coupled tile parameters using pinned host threads,
      cache and register constraints, and median-ranked successive halving.
"""
import argparse
import concurrent.futures
import datetime
import itertools
import os
import math
from pathlib import Path
import statistics
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TC = os.path.join(ROOT, 'toolchain', 'mlir')
R0OPT = os.path.join(ROOT, 'build', 'out', 'compiler', 'bin', 'r0-opt')
DRIVER = os.path.join(ROOT, 'compiler', 'tools', 'autotune_pfor.c')
TUNE = re.compile(r'tile_sizes \[([^\]]*)\](\s*)// tune: (.*)$')
LOWER = ['--convert-linalg-to-loops', '--convert-vector-to-scf=full-unroll=true',
         '--expand-strided-metadata', '--lower-affine', '--convert-scf-to-cf',
         '--ring0-lower-work', '--convert-vector-to-llvm', '--finalize-memref-to-llvm',
         '--convert-arith-to-llvm', '--convert-math-to-llvm',
         '--convert-ub-to-llvm', '--convert-cf-to-llvm',
         '--convert-func-to-llvm', '--reconcile-unrealized-casts']


def instantiate(schedule_text, params):
    out = []
    for line in schedule_text.splitlines(keepends=True):
        m = TUNE.search(line)
        if m:
            values = [v.strip() for v in m.group(1).split(',')]
            names = m.group(3).split()
            if len(names) != len(values):
                sys.exit(f'autotune: tune names {names} do not match {values}')
            for i, n in enumerate(names):
                if n != '_' and n in params:
                    values[i] = str(params[n])
            line = line[:m.start()] + 'tile_sizes [' + ', '.join(values) + ']' + \
                m.group(2) + '// tune: ' + m.group(3) + line[m.end():]
        out.append(line)
    return ''.join(out)


def defaults(schedule_text):
    params = {}
    for line in schedule_text.splitlines():
        m = TUNE.search(line)
        if m:
            for n, v in zip(m.group(3).split(), m.group(1).split(',')):
                if n != '_':
                    params[n] = int(v)
    return params


def read_tuned(path):
    params = {}
    for line in open(path):
        line = line.split('#', 1)[0].strip()
        if line:
            k, v = line.split('=')
            params[k.strip()] = int(v)
    return params


def l2_bytes(cpu):
    base = f'/sys/devices/system/cpu/cpu{cpu}/cache'
    for idx in sorted(os.listdir(base)):
        d = os.path.join(base, idx)
        try:
            level = open(os.path.join(d, 'level')).read().strip()
            kind = open(os.path.join(d, 'type')).read().strip()
            size = open(os.path.join(d, 'size')).read().strip()
        except OSError:
            continue
        if level == '2' and kind in ('Data', 'Unified'):
            return int(size.rstrip('K')) * 1024
    sys.exit(f'autotune: cannot determine L2 cache size of CPU {cpu}')


def space(name, cpus):
    """Candidate parameter sets satisfying the schedule's coupled constraints."""
    if name == 'audio':
        # W outputs per register tile: W / 8 ymm accumulators (W / 4 xmm on
        # the baseline copy), at most 8 of 16 vector registers.
        return [{'W': w} for w in (4, 8, 16, 32, 64)]
    if name == 'gemm':
        l2 = min(l2_bytes(cpu) for cpu in cpus)
        out = []
        for tm, tn, tk, rm, rn in itertools.product(
                (32, 64, 128), (32, 64, 128), (64, 128, 256, 512),
                (2, 4, 6, 8), (8, 16)):
            # One A block and one B block resident in half of L2 (the rest
            # for C and the streams).
            if 4 * (tm * tk + tk * tn) > l2 // 2:
                continue
            # rm x rn accumulators in 8-lane registers, plus the broadcast
            # A value and the B row: at most 16 registers.
            if rm * (rn // 8) + 1 + rn // 8 > 16:
                continue
            if tm % rm or tn % rn:
                continue
            out.append({'TM': tm, 'TN': tn, 'TK': tk, 'RM': rm, 'RN': rn})
        return out
    sys.exit(f'autotune: no parameter space for schedule {name}')


def run(cmd):
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def build(name, schedule_text, params, work, driver):
    """The candidate's benchmark executable in the directory `work`."""
    os.makedirs(work, exist_ok=True)
    sched = os.path.join(work, 'sched.mlir')
    with open(sched, 'w') as f:
        f.write(instantiate(schedule_text, params))
    bench = os.path.join(ROOT, 'compiler', 'transforms', f'{name}.bench.mlir')
    lowered = os.path.join(work, 'bench.ll.mlir')
    ll, obj, exe = (os.path.join(work, n) for n in ('bench.ll', 'bench.o', 'bench'))
    run([R0OPT, bench,
         f'--transform-preload-library=transform-library-paths={sched}',
         '--transform-interpreter', '--canonicalize', '--cse', *LOWER,
         '-o', lowered])
    run([os.path.join(TC, 'bin', 'mlir-translate'), '--mlir-to-llvmir', lowered, '-o', ll])
    run([os.path.join(TC, 'bin', 'opt'), '-passes=default<O3>', '-mcpu=native', ll, '-o', ll + '.bc'])
    run([os.path.join(TC, 'bin', 'llc'), '-O3', '-mcpu=native', '-relocation-model=pic',
         '-filetype=obj', ll + '.bc', '-o', obj])
    lib = os.path.join(TC, 'lib')
    run(['cc', '-o', exe, driver, obj, f'-L{lib}', '-lmlir_c_runner_utils',
         f'-Wl,-rpath,{lib}', '-lpthread', '-lm'])
    return exe


def measure(exe, cpus):
    """One run of a candidate on `cpus` (one pinned thread per CPU)."""
    r = subprocess.run([exe], check=True, capture_output=True, text=True,
                       env={**os.environ, 'R0_TUNE_THREADS': str(len(cpus))},
                       preexec_fn=lambda: os.sched_setaffinity(0, cpus))
    times = [float(v) for v in r.stdout.split()]
    if not times or not all(math.isfinite(t) and t > 0 for t in times):
        sys.exit(f'autotune: invalid timing from {exe}')
    return statistics.median(times)


def search(name, out, threads, cpus, jobs):
    schedule_path = os.path.join(ROOT, 'compiler', 'transforms', f'{name}.mlir')
    text = open(schedule_path).read()
    available = os.sched_getaffinity(0)
    if threads < 1 or jobs < 1:
        sys.exit('autotune: --threads and --jobs must be positive')
    if cpus is None:
        cores = {}
        for cpu in sorted(available):
            topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
            key = (topology / 'thread_siblings_list').read_text().strip()
            cores.setdefault(key, cpu)
        cpus = list(cores.values())
        cpus.extend(sorted(available.difference(cpus)))
        cpus = cpus[:threads]
    if len(cpus) != threads or len(set(cpus)) != threads or not available.issuperset(cpus):
        sys.exit(f'autotune: need {threads} distinct available CPUs, got {cpus}')
    cands = space(name, cpus)
    base = defaults(text)
    if base not in cands:
        cands.append(base)
    baseline = cands.index(base)
    samples = [[] for _ in cands]
    def score(i):
        return statistics.median(samples[i])
    rejected = []
    exes = {}
    with tempfile.TemporaryDirectory() as work:
        driver = os.path.join(work, 'driver.o')
        run(['cc', '-O2', '-c', DRIVER, '-o', driver])
        with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
            futs = {pool.submit(build, name, text, cands[i],
                                os.path.join(work, str(i)), driver): i
                    for i in range(len(cands))}
            for fut in concurrent.futures.as_completed(futs):
                i = futs[fut]
                try:
                    exes[i] = fut.result()
                except subprocess.CalledProcessError as e:
                    if i == baseline or e.cmd[0] != R0OPT:
                        sys.exit(f'autotune: {e.cmd[0]} failed: {e.stderr}')
                    print(f'autotune {name}: {cands[i]} rejected: '
                          f'{(e.stderr or "").strip().splitlines()[:1]}',
                          file=sys.stderr)
                    rejected.append(i)
        alive = sorted(exes)
        while True:
            for i in alive:
                t = measure(exes[i], cpus)
                samples[i].append(t)
                print(f'autotune {name}: {cands[i]} {t:.0f} ns', file=sys.stderr)
            if len(alive) <= 2:
                break
            alive.sort(key=score)
            alive = alive[:(len(alive) + 1) // 2]
        if baseline not in alive:
            alive.append(baseline)
        for i in alive:
            samples[i].clear()
        for _ in range(5):
            for i in alive:
                samples[i].append(measure(exes[i], cpus))
            alive.reverse()
    ranked = sorted(alive, key=lambda i: (score(i), i != baseline))
    win = cands[ranked[0]]
    cpu = next(line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
               if line.startswith('model name'))
    with open(out, 'w') as f:
        f.write(f'# compiler/tools/autotune.py search {name}: {cpu}, '
                f'{threads} threads on CPUs {",".join(map(str, cpus))}, '
                f'{datetime.date.today().isoformat()}\n')
        f.write(f'# {len(cands)} candidates, {len(rejected)} rejected by the '
                f'schedule; default {base}: {score(baseline):.0f} ns\n')
        f.write('# finalists (median ns per workload call):\n')
        for i in ranked:
            f.write(f'#   {cands[i]} {score(i):.0f}\n')
        for k, v in win.items():
            f.write(f'{k}={v}\n')
    print(f'autotune {name}: {win} -> {out}', file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    i = sub.add_parser('instantiate')
    i.add_argument('schedule')
    i.add_argument('tuned')
    i.add_argument('-o', dest='out', required=True)
    s = sub.add_parser('search')
    s.add_argument('name')
    s.add_argument('-o', dest='out')
    s.add_argument('--threads', type=int, default=4,
                   help='CPUs a measured run uses (default 4, the guest default)')
    s.add_argument('--cpus', type=lambda v: [int(c) for c in v.split(',')],
                   help='comma-separated CPUs of the measured runs '
                        '(default: one thread per core before SMT siblings)')
    s.add_argument('--jobs', type=int, default=os.cpu_count(),
                   help='concurrent candidate builds (default: all CPUs)')
    a = ap.parse_args()
    if a.cmd == 'instantiate':
        text = instantiate(open(a.schedule).read(), read_tuned(a.tuned))
        with open(a.out, 'w') as f:
            f.write(text)
    else:
        search(a.name, a.out or os.path.join(ROOT, 'compiler', 'transforms',
                                             f'{a.name}.tuned'),
               a.threads, a.cpus, a.jobs)


if __name__ == '__main__':
    main()
