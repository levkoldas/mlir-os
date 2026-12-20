# A deliberate kernel fault: test_trace_crash (guest/test/core/
# trace_test.mlir) enables the trace rings, then loads from a non-canonical
# address two indirect calls deep, so the #GP panics.  The panic report
# (core/idt.mlir) must show the register dump, the control registers and
# task, a symbolic stack trace through the faulting function and its
# callers, and trace-ring records, ending with its end marker; QEMU is
# stopped once that marker is on the console (the guest halts).
# tools/symbolize.py resolves the report again from the ELF symbol table
# of IMAGE: the faulting rip and frame #0 must name trace_crash_fault and
# every guest-named frame must agree with the ELF (its exit status).
timeout=600
qemu_args() { printf '%s\n' -device virtio-rng-pci; }
run() {
  local args
  mapfile -t args < <(qemu_args)
  boot --kill-at '^---\[ end panic \]---$' 1 "$LOG" "$timeout" "$IMAGE" "${args[@]}"
}
check() {
  local f=0 l
  for l in '^PANIC exception 000000000000000d rip=[0-9a-f]{16} err=' \
    '^ r15=[0-9a-f]{16} r14=' '^ rcx=[0-9a-f]{16} rax=[0-9a-f]{16} err=[0-9a-f]{16} rip=' \
    '^ rbp=[0-9a-f]{16}$' '^ cr0=[0-9a-f]{16} cr2=[0-9a-f]{16} cr3=[0-9a-f]{16} cr4=' \
    '^ task [0-9]+ ' '^Call trace:$' \
    '^  #0 [0-9a-f]{16} trace_crash_fault\+0x[0-9a-f]+$' \
    '^  #[0-9]+ [0-9a-f]{16} trace_crash_mid\+0x[0-9a-f]+$' \
    '^  #[0-9]+ [0-9a-f]{16} test_trace_crash\+0x[0-9a-f]+$' \
    '^trace cpu [0-9]+, events [0-9]+$' \
    '^  [0-9]+ [0-9a-f]{16} (irq|switch|wake|timer) [0-9a-f]{16} [0-9a-f]{16}' \
    '^  [0-9]+ [0-9a-f]{16} exc 000000000000000d [0-9a-f]{16}$' \
    '^  [0-9]+ [0-9a-f]{16} panic 000000000000000d 0{16}$' \
    '^---\[ end panic \]---$'; do
    grep -aqE "$l" "$LOG" || { echo "missing /$l/"; f=1; }
  done
  # At least two symbolized frames.
  local n
  n=$(grep -acE '^  #[0-9]+ [0-9a-f]{16} [A-Za-z_][A-Za-z0-9_.]*\+0x[0-9a-f]+$' "$LOG")
  (( n >= 2 )) || { echo "only $n symbolized frames"; f=1; }
  python3 tools/symbolize.py --elf "$IMAGE" "$LOG" > "$W/symbolized.txt" || { echo "symbolize.py failed"; f=1; }
  cat "$W/symbolized.txt"
  for l in '^PANIC exception 000000000000000d rip=[0-9a-f]{16} trace_crash_fault\+0x[0-9a-f]+$' \
    '^  #0 [0-9a-f]{16} trace_crash_fault\+0x[0-9a-f]+$' \
    '^  #[0-9]+ [0-9a-f]{16} test_trace_crash\+0x[0-9a-f]+$'; do
    grep -qE "$l" "$W/symbolized.txt" || { echo "symbolized report lacks /$l/"; f=1; }
  done
  return $f
}
