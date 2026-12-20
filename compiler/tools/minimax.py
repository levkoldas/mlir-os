#!/usr/bin/env python3
"""Polynomial tables of the approx dialect (compiler/lib/Conversion/LowerMath.cpp).

  minimax.py [-o compiler/lib/Conversion/ApproxTables.inc]

For every approx function and every polynomial length this computes the
minimax polynomial for the relative error of the f32 kernel, rounds its
coefficients to f32, measures the error of the complete f32 evaluation the
lowering emits (range reduction, Horner evaluation, reconstruction, all in
IEEE single precision without contraction, exactly as numpy's float32 ops
round) against the double-precision reference in units in the last place
of the f32 result, and writes the coefficients together with the measured
bound.  ring0-lower-math picks the shortest polynomial whose bound meets
an op's `ulp` contract.

Kernels (reduced argument r, t = r*r):
  sin   r + (r t) P(t),   |r| <= pi/4   (fdlibm/musl __sindf form)
  cos   1 + t Q(t),       |r| <= pi/4   (musl __cosdf form)
  log2  k + f P(f),       x = 2^k (1+f), sqrt(1/2) <= 1+f < sqrt(2)
                          (musl logf reduction by the bits of sqrt(1/2))
sin/cos reduce in f64 (musl __rem_pio2f: n = rint(x 2/pi), r = x - n pio2_1
- n pio2_1t with a 33-bit pio2_1), exact enough for |x| < 2^28 pi/2.

Algorithms: the Remez exchange algorithm (E. Remez 1934; multi-point
exchange as in Cody, Fraser and Hart, "Rational Chebyshev approximations
using linear equations", Numer. Math. 1968) for the weighted relative-error
minimax problem on a dense grid, O(I (n^3 + G n)) for I iterations, n terms
and G grid points; then the coefficients are rounded to f32 one at a
time, highest power first, re-optimising the remaining ones after each
rounding (Brisebarre, Muller and Tisserand, "Computing machine-efficient
polynomial approximations", ACM TOMS 2006, the greedy form used by Sollya's
fpminimax).  The measurement is exhaustive over every f32 where the error
peaks: the kernels over [2^-12, pi/4] (below, the polynomial term is
under 2^-25 of the result), sin/cos after reduction over [pi/4, 8) plus the
f32 values nearest to the first 2^20 multiples of pi/2 (where the
reduction cancels most) and 2^22 log-uniform arguments up to 2^28 pi/2,
log2 over [1/2, 4) (every mantissa for k = -1, 0, 1; the relative error
peaks near x = 1) plus subnormals and 2^22 random positive floats; O(N n)
for N arguments and n terms.
"""
import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

F32 = np.float32
SQRT_HALF = float(np.frombuffer(np.uint32(0x3F3504F3).tobytes(), np.float32)[0])
PIO2_1 = 1.57079631090164184570e00  # first 33 bits of pi/2
PIO2_1T = 1.58932547735281966916e-08  # pi/2 - PIO2_1
INV_PIO2 = 6.36619772367581382433e-01
TOINT = 1.5 * 2.0**52
SINCOS_DOMAIN = 2.0**28 * math.pi / 2
MAX_TERMS = 11  # log2's longest polynomial


def remez(f, w, a, b, powers, fixed, iters=60, grid=200001):
    """Minimax p(t) = sum c_j t^powers[j] of w(t) (f(t) - fixed(t) - p(t))
    on [a, b]; returns (coefficients, levelled error)."""
    n = len(powers)
    k = np.arange(grid)
    g = (a + b) / 2 - (b - a) / 2 * np.cos(np.pi * k / (grid - 1))
    fg, wg, xg = f(g), w(g), fixed(g)
    ref = (a + b) / 2 - (b - a) / 2 * np.cos(np.pi * np.arange(n + 1) / n)
    idx = np.searchsorted(g, ref).clip(0, grid - 1)
    basis = np.stack([g**p for p in powers], axis=1)
    c = None
    e = 0.0
    for _ in range(iters):
        t = g[idx]
        sgn = (-1.0) ** np.arange(n + 1)
        m = np.concatenate([basis[idx], (sgn / wg[idx])[:, None]], axis=1)
        sol = np.linalg.solve(m, fg[idx] - xg[idx])
        c, e = sol[:n], abs(sol[n])
        err = wg * (fg - xg - basis @ c)
        # One extremum per maximal run of equal sign.
        s = np.sign(err)
        s[s == 0] = 1
        cuts = np.flatnonzero(np.diff(s)) + 1
        runs = np.split(np.arange(grid), cuts)
        ext = [r[np.argmax(np.abs(err[r]))] for r in runs]
        while len(ext) > n + 1:
            if abs(err[ext[0]]) < abs(err[ext[-1]]):
                ext.pop(0)
            else:
                ext.pop()
        if len(ext) < n + 1:
            break
        idx = np.array(ext)
        if np.max(np.abs(err)) <= e * (1 + 1e-9):
            break
    return c, float(np.max(np.abs(wg * (fg - xg - basis @ c))))


def fpminimax(f, w, a, b, powers):
    """Remez, then f32 rounding coefficient by coefficient with re-fitting,
    from the highest power down: the powers left to fit always include the
    constant term, so they stay a Haar system (Remez's alternation theorem
    holds) even on intervals that contain 0, where {t, t^2, ...} is not."""
    fixed = {}
    for j in reversed(range(len(powers))):
        def fixed_part(t, done=dict(fixed)):
            return sum((c * t**p for p, c in done.items()), np.zeros_like(t))

        c, _ = remez(f, w, a, b, powers[: j + 1], fixed_part)
        fixed[powers[j]] = float(F32(c[j]))
    return [F32(fixed[p]) for p in powers]


def horner(t, c):
    acc = np.full_like(t, c[-1])
    for k in reversed(c[:-1]):
        acc = F32(k) + t * acc
    return acc


def ulp32(y):
    """Spacing of f32 numbers at the magnitude of the f64 value y."""
    ay = np.abs(y)
    _, ex = np.frexp(ay)
    sp = np.ldexp(1.0, ex - 24)
    return np.maximum(sp, 2.0**-149)


def ulp_error(got, ref):
    return np.abs(got.astype(np.float64) - ref) / ulp32(ref)


# ---------------------------------------------------------------- sin / cos


def series(t, coef):
    s = np.zeros_like(t)
    for c in reversed(coef):
        s = s * t + c
    return s


SIN_SERIES = [(-1.0) ** k / math.factorial(2 * k + 1) for k in range(1, 25)]
COS_SERIES = [(-1.0) ** k / math.factorial(2 * k) for k in range(1, 25)]


def reduce_pio2(x):
    """musl __rem_pio2f in f64: (n mod 4, r as f32)."""
    xd = x.astype(np.float64)
    fn = (xd * INV_PIO2 + TOINT) - TOINT
    y = (xd - fn * PIO2_1) - fn * PIO2_1T
    return (fn.astype(np.int64) & 3), y.astype(np.float32)


def sin_kernel(r, p):
    t = r * r
    return r + (r * t) * horner(t, p)


def cos_kernel(r, q):
    t = r * r
    return F32(1.0) + t * horner(t, q)


def sincos(x, p, q, is_sin):
    n, r = reduce_pio2(x)
    s, c = sin_kernel(r, p), cos_kernel(r, q)
    if is_sin:
        v = [s, c, -s, -c]
    else:
        v = [c, -s, -c, s]
    return np.select([n == 0, n == 1, n == 2], v[:3], v[3])


def all_f32(lo, hi):
    """Every f32 in [lo, hi) for 0 < lo < hi."""
    a = np.frombuffer(np.float32(lo).tobytes(), np.uint32)[0]
    b = np.frombuffer(np.float32(hi).tobytes(), np.uint32)[0]
    step = 1 << 22
    for s in range(int(a), int(b), step):
        yield np.arange(s, min(s + step, int(b)), dtype=np.uint32).view(np.float32)


def sincos_samples(rng):
    # sin and cos are odd and even and the reduction is symmetric, so the
    # positive arguments decide; below pi/4 the kernel measurement covers.
    yield from all_f32(0.78515625, 8.0)
    n = np.arange(1, 1 << 20, dtype=np.float64)
    near = (n * (math.pi / 2)).astype(np.float32)
    bits = near.view(np.uint32)
    for d in (-1, 0, 1):
        yield (bits.astype(np.int64) + d).astype(np.uint32).view(np.float32)
    u = rng.uniform(math.log(8.0), math.log(SINCOS_DOMAIN), 1 << 22)
    yield np.exp(u).astype(np.float32)


def kernel_samples_r():
    # Below 2^-12 the polynomial term is under 2^-25 of the result.
    yield from all_f32(2.0**-12, 0.78539825)  # up to f32(pi/4) inclusive


def measure_sincos(p, q, is_sin):
    rng = np.random.default_rng(1)
    worst = 0.0
    for x in sincos_samples(rng):
        x = x[x.astype(np.float64) < SINCOS_DOMAIN]
        got = sincos(x, p, q, is_sin)
        xd = x.astype(np.float64)
        ref = np.sin(xd) if is_sin else np.cos(xd)
        worst = max(worst, float(ulp_error(got, ref).max()))
    return worst


def measure_kernel(p, is_sin):
    """Error over |r| <= pi/4 alone (approx ops with bound <= pi/4)."""
    worst = 0.0
    for r in kernel_samples_r():
        got = sin_kernel(r, p) if is_sin else cos_kernel(r, p)
        rd = r.astype(np.float64)
        ref = np.sin(rd) if is_sin else np.cos(rd)
        worst = max(worst, float(ulp_error(got, ref).max()))
    return worst


# ---------------------------------------------------------------------- log2


def log2_f32(x, p):
    ix = x.view(np.uint32).astype(np.int64)
    sub = ix < 0x00800000
    with np.errstate(over="ignore"):  # only subnormals take the product
        scaled = (x * F32(2.0**23)).view(np.uint32).astype(np.int64)
    ix = np.where(sub, scaled, ix)
    k0 = np.where(sub, -23, 0)
    ix = ix - 0x3F3504F3
    k = (ix >> 23) + k0
    m = ((ix & 0x007FFFFF) + 0x3F3504F3).astype(np.uint32).view(np.float32)
    f = m - F32(1.0)
    return k.astype(np.float32) + f * horner(f, p)


def measure_log2(p):
    rng = np.random.default_rng(2)
    worst = 0.0

    def chunks():
        # Every mantissa with k = -1, 0, 1 (the largest relative errors are
        # near x = 1, where the result is small), subnormals, and random
        # positive finite arguments.
        yield from all_f32(0.5, 4.0)
        yield np.arange(1, 1 << 23, 97, dtype=np.uint32).view(np.float32)
        u = rng.uniform(1, 0x7F7FFFFF, 1 << 22).astype(np.uint32)
        yield u.view(np.float32)

    for x in chunks():
        got = log2_f32(x, p)
        ref = np.log2(x.astype(np.float64))
        worst = max(worst, float(ulp_error(got, ref).max()))
    return worst


# ------------------------------------------------------------------- driver


def fit_sin(terms):
    b = (math.pi / 4) ** 2

    def f(t):
        return series(t, SIN_SERIES)

    def w(t):
        r = np.sqrt(t)
        return t * r / np.sin(r)

    return fpminimax(f, w, 1e-12, b, list(range(terms)))


def fit_cos(terms):
    b = (math.pi / 4) ** 2

    def f(t):
        return series(t, COS_SERIES)

    def w(t):
        return t / np.cos(np.sqrt(t))

    return fpminimax(f, w, 1e-12, b, list(range(terms)))


def fit_log2(terms):
    a, b = SQRT_HALF - 1.0, 2 * SQRT_HALF - 1.0

    def f(t):
        z = np.where(t == 0, 1.0, t)
        return np.where(t == 0, 1 / math.log(2), np.log1p(z) / (z * math.log(2)))

    def w(t):
        return 1 / f(t)

    return fpminimax(f, w, a, b, list(range(terms)))


def hexf(v):
    return float(v).hex() + "f"


def emit(name, entries, out):
    out.append(f"constexpr ApproxPoly k{name}[] = {{")
    for ulp, c in entries:
        cs = ", ".join(hexf(v) for v in c)
        out.append(f"    {{{ulp}, {len(c)}, {{{cs}}}}},")
    out.append("};")


def fit_measure(name, terms):
    """One pool task: the f32 fit of `terms` terms and its measured error."""
    if name == "Log2":
        c = fit_log2(terms)
        return c, measure_log2(c)
    c = (fit_sin if name == "Sin" else fit_cos)(terms)
    return c, measure_kernel(c, name == "Sin")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-o", default="compiler/lib/Conversion/ApproxTables.inc")
    args = ap.parse_args()
    out = [
        "// Generated by compiler/tools/minimax.py; do not edit.",
        "// Sin and Cos: the kernel alone, |r| <= pi/4; the f64 reduction adds",
        "// at most 1 ulp (the generator checks every pair).",
        "struct ApproxPoly {",
        "  unsigned ulp;   // measured max error of the f32 evaluation, rounded up",
        "  unsigned terms;",
        f"  float c[{MAX_TERMS}]; // coefficients from the lowest order",
        "};",
    ]
    # Every fit and its measurement is one task, all submitted up front: the
    # Sin, Cos and Log2 fits are independent, and only the reduced sin/cos
    # measurement of a length waits for that length's Sin and Cos fits.
    with ProcessPoolExecutor() as pool:
        kern_f = {name: [pool.submit(fit_measure, name, n) for n in range(1, 5)]
                  for name in ("Sin", "Cos")}
        log2_f = [pool.submit(fit_measure, "Log2", n)
                  for n in range(3, MAX_TERMS + 1)]
        full_f = []
        for sin_f, cos_f in zip(kern_f["Sin"], kern_f["Cos"]):
            p, q = sin_f.result()[0], cos_f.result()[0]
            for is_sin in (True, False):
                full_f.append((p, q, is_sin,
                               pool.submit(measure_sincos, p, q, is_sin)))
        kern = {}
        for name in ("Sin", "Cos"):
            kern[name] = []
            for fut in kern_f[name]:
                c, e = fut.result()
                print(f"{name} kernel terms={len(c)} ulp={e:.3f}",
                      file=sys.stderr)
                kern[name].append((math.ceil(e), c))
            emit(name, kern[name], out)
        for p, q, is_sin, fut in full_f:
            full = fut.result()
            allow = max(kern["Sin"][len(p) - 1][0], kern["Cos"][len(q) - 1][0]) + 1
            print(f"{'sin' if is_sin else 'cos'} reduced terms={len(p)} "
                  f"ulp={full:.3f} allowance={allow}", file=sys.stderr)
            if full > allow:
                sys.exit(f"reduction exceeds the 1 ulp allowance: {full}")
        entries = []
        for fut in log2_f:
            c, e = fut.result()
            print(f"Log2 terms={len(c)} ulp={e:.3f}", file=sys.stderr)
            entries.append((math.ceil(e), c))
        emit("Log2", entries, out)
    with open(args.o, "w") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
