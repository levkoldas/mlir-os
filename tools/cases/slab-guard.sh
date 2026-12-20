# Slab free-list hardening (guest/mm/slab.mlir): two boots, each running
# one test of guest/test/mm/slab_test.mlir that panics by design and is
# killed once the report is on the serial line.  test_slab_guard_link
# overwrites the free-list link of a free object (an overflow or a write
# after free) and allocates until the slab layer reaches it;
# test_slab_guard_double_free frees an object twice.  Each test prints
# "slab guard: object <x>" first; the check finds the matching panic
# naming that object and a stack trace through the slab layer.  The boots
# share nothing (own logs, no disks) and run at once (boots=2): 11.0-12.1 s
# wall against 22.8-23.0 s one after the other (2026-12-18, --jobs 2, two
# alternating rounds).
timeout=300
logs=("$OUT/slab-guard-link.log" "$OUT/slab-guard-dfree.log")
boots=2
run() {
  local link dfree
  BOOT_APPEND="case=slab-guard only=test_slab_guard_link" boot --kill-at '^---\[ end panic \]---$' 1 \
    "${logs[0]}" "$timeout" "$IMAGE" &
  link=$!
  BOOT_APPEND="case=slab-guard only=test_slab_guard_double_free" boot --kill-at '^---\[ end panic \]---$' 1 \
    "${logs[1]}" "$timeout" "$IMAGE" &
  dfree=$!
  wait "$link"
  link=$?
  wait "$dfree" && return "$link"
}
# guard_panic LOG MESSAGE FRAME: the object LOG's test printed is the code
# of the PANIC line with MESSAGE, and the trace names FRAME (with the
# ".llvm.<hash>" suffix ThinLTO gives a module-local function it promotes
# when another module imports a reference to it).
guard_panic() {
  local log=$1 msg=$2 frame=$3 x
  x=$(grep -aoE '^slab guard: object [0-9a-f]{16}$' "$log" | awk '{print $4}')
  [[ -n $x ]] || { echo "$log: no 'slab guard: object' line"; return 1; }
  grep -aqF "PANIC $msg $x" "$log" || { echo "$log: no 'PANIC $msg $x'"; return 1; }
  grep -aqE "^  #[0-9]+ [0-9a-f]{16} $frame(\.llvm\.[0-9]+)?\+0x[0-9a-f]+$" "$log" ||
    { echo "$log: no $frame frame in the stack trace"; return 1; }
}
check() {
  guard_panic "${logs[0]}" 'slab: corrupted free-list link (overflow or use after free) in object' central_alloc &&
    guard_panic "${logs[1]}" 'slab: double free of object' central_free
}
