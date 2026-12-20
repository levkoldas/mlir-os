#!/usr/bin/env python3
"""Constant-time code check of the crypto library's secret-handling kernels.

    tools/ct_check.py ELF...    (build/out/test/os.elf.x86-64 and .x86-64-v3)

Constant-time selects are written as masks in IR (guest/crypto/ct.mlir,
SPEC 19.2), but a mask built from a bit LLVM can prove to be 0 or 1 is
folded back into `select i1`, which the backend may lower to a branch or an
address-selected load: ecdsa's Montgomery multiplication did exactly that
on its secret final-subtraction borrow (`testb $1,%al; jne`).  This check
disassembles every function in FUNCS in each ELF and counts its forward
conditional jumps, the shape an if/else on a value compiles to; a function
with more than its reviewed allowance of public ones (lengths, loop
guards) fails.  Backward conditional jumps are allowed: they are the
latches of the counted loops (over limbs, digits, bits of a public
length) these kernels contain.

A listed name covers every symbol whose name, with LLVM's ThinLTO
promotion suffix `.llvm.<n>` dropped, is the name itself or the name plus
a ring0-specialize suffix `.s<k>` (ge_dbl.s0, ge_dbl.s1).  A listed
function absent from an ELF (renamed, or inlined into its callers) fails
the check too, so coverage cannot silently disappear: update FUNCS (or
check the caller instead) when that happens.
"""

import re
import subprocess
import sys
from pathlib import Path

TC = Path(__file__).resolve().parent.parent / "toolchain" / "build" / "bin"

# Functions that take secret inputs and must not branch on them, by module,
# with the number of forward conditional jumps on public values each may
# hold (the largest count over both variants); every other forward jump
# fails.  A count is a reviewed exception: raise one only after reading the
# new branch's condition in the disassembly.
FUNCS = {
    # guest/crypto/ct.mlir; ct_memeq: four on the length n (the unrolled
    # word loop, its remainder and the byte tail).
    "ct_select": 0, "ct_memeq": 4,
    # guest/crypto/fe25519.mlir (5 x 51-bit field); fe25519_sqn: the guard
    # of its loop over the public square count.
    "fe25519_cswap": 0, "fe25519_cmov": 0, "fe25519_add": 0,
    "fe25519_sub": 0, "fe25519_neg": 0, "fe25519_mul": 0, "fe25519_sq": 0,
    "fe25519_sqn": 1, "fe25519_mul_small": 0, "fe25519_invert": 0,
    "fe25519_tobytes": 0,
    # guest/crypto/x25519.mlir (4 x 64-bit field)
    "f64_mul": 0, "f64_sq": 0,
    # guest/crypto/ed25519.mlir; ge_scalarmult_base: the exit of its digit
    # recoding loop (index 63, baseline variant).
    "btab_select": 0, "ge_add": 0, "ge_madd": 0, "ge_dbl": 0,
    "ge_scalarmult_base": 1, "sc_reduce": 0, "ed25519_base_u": 0,
    # guest/crypto/p256.mlir (p256_madd is inlined into comb_add); sinv:
    # the exit of its window loop (counter).
    "p256_add": 0, "p256_finish": 0, "comb_add": 0,
    "recode": 0, "mul_base": 0, "mul_var": 0, "sinv": 1,
    # guest/crypto/poly1305.mlir: whether a partial block is pending (the
    # message length).
    "poly1305_final": 1,
    # guest/crypto/aes.mlir (bitsliced software AES; ct_mix_columns is
    # inlined into ct_enc4); ct_enc4: the guard of its loop over the rounds.
    "ct_sbox": 0, "ct_ortho": 0, "ct_shift_rows": 0, "ct_enc4": 1,
    # guest/crypto/clmul.mlir (software GHASH/POLYVAL multiply, bmul64
    # inlined)
    "clmul64_ct": 0,
}

SUFFIX = re.compile(r"\.llvm\.\d+$")
SPEC = re.compile(r"\.s\d+$")
HEAD = re.compile(r"^([0-9a-f]+) <(.+)>:$")
JCC = re.compile(r"^\s*([0-9a-f]+):\s+(j[a-z]+|loop[a-z]*)\s+0x([0-9a-f]+)")


def listed(sym):
    base = SUFFIX.sub("", sym)
    if base in FUNCS:
        return base
    plain = SPEC.sub("", base)
    return plain if plain != base and plain in FUNCS else None


def check(elf):
    nm = subprocess.run([TC / "llvm-nm", "--defined-only", elf],
                        check=True, capture_output=True, text=True).stdout
    syms = {}
    for line in nm.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] in "tT":
            name = listed(parts[2])
            if name:
                syms.setdefault(name, []).append(parts[2])
    errors = [f"{elf}: {f} not found" for f in FUNCS if f not in syms]
    names = sorted({s for v in syms.values() for s in v})
    dis = subprocess.run([TC / "llvm-objdump", "-d", "--no-show-raw-insn",
                          "--disassemble-symbols=" + ",".join(names), elf],
                         check=True, capture_output=True, text=True).stdout
    cur, start, seen = None, 0, 0
    forward = {}
    for line in dis.splitlines():
        m = HEAD.match(line)
        if m:
            cur, start, seen = m.group(2), int(m.group(1), 16), seen + 1
            continue
        m = JCC.match(line)
        if m and m.group(2) != "jmp":
            at, target = int(m.group(1), 16), int(m.group(3), 16)
            if target > at:
                forward.setdefault(cur, []).append(
                    f"+{at - start:#x} {m.group(2)} +{target - start:#x}")
    for sym, jumps in sorted(forward.items()):
        allowed = FUNCS[listed(sym)]
        if len(jumps) > allowed:
            errors.append(f"{elf}: {sym}: {len(jumps)} forward conditional "
                          f"jumps, {allowed} allowed: {', '.join(jumps)}")
    if seen < len(names):
        errors.append(f"{elf}: disassembled {seen} of {len(names)} symbols")
    return errors, len(names)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    bad = []
    for elf in sys.argv[1:]:
        errors, n = check(elf)
        bad += errors
        print(f"ct_check: {elf}: {n} symbols, {len(errors)} errors")
    for e in bad:
        print("ct_check:", e)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
